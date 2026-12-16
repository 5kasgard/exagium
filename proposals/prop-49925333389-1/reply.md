```hypothesis
Family: label-dft. Compute 33 DFT magnitudes (real-valued spectrum) of the 64-sample window and classify with a linear model.
Why: Anomalies (spike, level shift, frequency change) manifest distinctly in the frequency domain; a linear classifier on spectral magnitudes captures them with far fewer parameters than a time-domain linear model.
Failure signal: If dev accuracy does not exceed label-linear, the anomalies are better detected in the time domain or the linear model on raw bytes already captures the spectral information.
```

```python
"""label-dft: DFT magnitudes + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4446544C  # "DFTL" little-endian
D = 33  # DFT magnitudes for k=0..32 (64 real samples -> 33 unique magnitudes)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dft_magnitudes(x):  # x: (n, 64) float32 in [-4, 4]
    n = x.shape[0]
    mag = np.zeros((n, D), dtype=np.float32)
    # precompute cos/sin tables
    cos_t = np.cos(2 * np.pi * np.arange(D)[:, None] * np.arange(64) / 64).astype(np.float32)  # (33,64)
    sin_t = np.sin(2 * np.pi * np.arange(D)[:, None] * np.arange(64) / 64).astype(np.float32)
    # k=0 and k=32 have sin=0, but we compute anyway
    real = x @ cos_t.T  # (n,33)
    imag = -x @ sin_t.T
    mag = np.sqrt(real * real + imag * imag)
    return mag


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Convert bytes to physical signal: (byte/255)*8 - 4
    X_sig = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0

    # Compute DFT magnitudes
    X_feat = dft_magnitudes(X_sig)  # (n, 33)

    # Standardize features
    mean = X_feat.mean(axis=0)
    std = X_feat.std(axis=0)
    std[std == 0] = 1.0
    X_feat = (X_feat - mean) / std

    n, d = X_feat.shape
    assert d == D

    rng = np.random.default_rng(SEED)
    # Linear model: W (d, C), b (C)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X_feat[idx], y[idx]
            # Softmax gradient
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            # Gradients
            gW = z.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights.bin
    # header: magic, d, C, reserved (4 int32)
    header = struct.pack("<4i", MAGIC, d, C, 0)
    # mean (d), std (d), W (d*C), b (C) all float32 little-endian
    body = mean.astype("<f4").tobytes() + std.astype("<f4").tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-dft inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4446544C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != 33 || C != 2) { fprintf(stderr, "bad dimensions d=%d C=%d\n", d, C); return 3; }
    long expected = 16 + (long)d * 4 * 2 + (long)d * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *W    = std + d;
    const float *b    = W + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *signal = malloc(64 * sizeof(float));
    float *mag    = malloc(d * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    // Precompute cos/sin tables for DFT (k=0..32, n=0..63)
    float cos_t[33][64], sin_t[33][64];
    for (int k = 0; k < 33; k++) {
        for (int n = 0; n < 64; n++) {
            double angle = 2.0 * M_PI * k * n / 64.0;
            cos_t[k][n] = cos(angle);
            sin_t[k][n] = sin(angle);
        }
    }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert bytes to signal in [-4,4]
        for (int j = 0; j < 64; j++) {
            signal[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }

        // Compute DFT magnitudes for k=0..32
        for (int kk = 0; kk < 33; kk++) {
            float real = 0.0f, imag = 0.0f;
            for (int n = 0; n < 64; n++) {
                real += signal[n] * cos_t[kk][n];
                imag -= signal[n] * sin_t[kk][n];
            }
            mag[kk] = sqrtf(real * real + imag * imag);
        }

        // Standardize
        for (int kk = 0; kk < d; kk++) {
            mag[kk] = (mag[kk] - mean[kk]) / std[kk];
        }

        // Linear classification
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int kk = 0; kk < d; kk++) {
            float mv = mag[kk];
            for (int c = 0; c < C; c++) scores[c] += mv * W[(long)kk * C + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(signal); free(mag); free(scores);
    if (x) free(x);
    return 0;
}
```