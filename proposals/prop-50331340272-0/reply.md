```hypothesis
Family: label-dft-linear. The 64-byte windows are quantized noisy sinusoids; anomalies (spike, level shift, frequency change) alter the spectral profile. Computing 32 DFT magnitudes captures the periodic structure globally, and a linear classifier on normalized magnitudes should separate normal from anomalous windows better than per-byte linear models. If anomalies manifest as broadband noise that overlaps the signal spectrum, the DFT features may not improve over label-linear.
```

```python
"""label-dft-linear: DFT magnitudes + linear classifier for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format: magic 0x4446544C, int32 d=32 H=0 C=2, float32 mean[32], std[32], W[32][2], b[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
DFT_BINS = 32  # use first 32 bins of 64-point real DFT (0..31)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X_bytes.shape
    assert d == 64

    # Convert bytes to float in [-4, 4] (inverse of (x+4)/8*255 rounded)
    X = (X_bytes.astype(np.float32) * (8.0 / 255.0)) - 4.0

    # Compute DFT magnitudes for bins 0..31
    # Using numpy.fft.rfft (returns 33 bins for 64 real points), take first 32
    X_fft = np.fft.rfft(X, n=64)  # shape (n, 33)
    mags = np.abs(X_fft[:, :DFT_BINS]).astype(np.float32)  # (n, 32)

    # Standardize features
    mean = mags.mean(axis=0)
    std = mags.std(axis=0)
    std[std == 0] = 1.0
    Z = (mags - mean) / std

    rng = np.random.default_rng(SEED)
    # Linear model: W[32, 2], b[2]
    W = (rng.uniform(-1, 1, (DFT_BINS, C)) * math.sqrt(6.0 / DFT_BINS)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Softmax gradient
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Write weights
    magic = 0x4446544C  # 'DFTL' little-endian
    out = struct.pack("<4i", magic, DFT_BINS, 0, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-dft-linear inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: 1 byte class (0 or 1).
 * Weights format: magic 0x4446544C, int32 d=32 H=0 C=2,
 * float32 mean[32], std[32], W[32][2], b[2]. */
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
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 32 || H != 0 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (d + d + d * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *W    = std + d;
    const float *b    = W + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    /* Precompute twiddle factors for 64-point DFT, bins 0..31 */
    float *cos_tbl = malloc(sizeof(float) * d * 64);
    float *sin_tbl = malloc(sizeof(float) * d * 64);
    for (int k = 0; k < d; k++) {
        for (int n = 0; n < 64; n++) {
            double angle = 2.0 * M_PI * k * n / 64.0;
            cos_tbl[k * 64 + n] = cos(angle);
            sin_tbl[k * 64 + n] = sin(angle);
        }
    }

    float *mag = malloc(sizeof(float) * d);
    float *norm = malloc(sizeof(float) * d);
    float score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* Convert bytes to float in [-4, 4] */
        float buf[64];
        for (int j = 0; j < 64; j++) {
            buf[j] = xi[j] * (8.0f / 255.0f) - 4.0f;
        }

        /* Compute DFT magnitudes for bins 0..31 */
        for (int kk = 0; kk < d; kk++) {
            float re = 0.0f, im = 0.0f;
            const float *ct = cos_tbl + kk * 64;
            const float *st = sin_tbl + kk * 64;
            for (int n = 0; n < 64; n++) {
                re += buf[n] * ct[n];
                im += buf[n] * st[n];
            }
            mag[kk] = sqrtf(re * re + im * im);
        }

        /* Normalize */
        for (int kk = 0; kk < d; kk++) {
            norm[kk] = (mag[kk] - mean[kk]) / std[kk];
        }

        /* Linear classifier */
        score[0] = b[0]; score[1] = b[1];
        for (int kk = 0; kk < d; kk++) {
            score[0] += norm[kk] * W[kk * 2 + 0];
            score[1] += norm[kk] * W[kk * 2 + 1];
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(cos_tbl); free(sin_tbl); free(mag); free(norm);
    if (x) free(x);
    return 0;
}
```