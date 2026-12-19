```hypothesis
Family: label-fft-linear. Compute 33-bin DFT magnitudes from dequantized 64-sample windows, normalize per bin, then logistic regression. Anomalies (spike, level shift, frequency change) alter the spectrum distinctly; linear model on spectral magnitudes should capture this better than on raw time-domain bytes. If dev accuracy does not exceed label-linear, the hypothesis fails.
```

```python
"""label-fft-linear: DFT magnitudes + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4646544C  # "LTTF"
N_FFT = 64
N_BINS = 33  # rfft of 64 real -> 33 complex bins


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    # load raw bytes
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # dequantize: (x+4)/8*255 -> x = byte/255*8 - 4
    X_float = X_bytes.astype(np.float32) * (8.0 / 255.0) - 4.0

    # DFT magnitudes (rfft)
    X_fft = np.abs(np.fft.rfft(X_float, n=N_FFT, axis=1)).astype(np.float32)  # (n, 33)

    # normalize per bin
    mean = X_fft.mean(axis=0)
    std = X_fft.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X_fft - mean) / std

    # logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = np.zeros((N_BINS, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X_norm[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<ii", MAGIC, N_BINS)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fft-linear inference: ./infer weights.bin in.rec N */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x4646544C) { fprintf(stderr, "bad magic\n"); return 3; }
    int n_bins = hdr[1];
    if (n_bins != 33) { fprintf(stderr, "unexpected n_bins %d\n", n_bins); return 3; }
    /* layout: magic(4), n_bins(4), mean[33], std[33], W[33*2], b[2] */
    size_t expected = 8 + 4 * (33 + 33 + 33 * 2 + 2);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    float *mean = (float *)(wb + 8);
    float *std = mean + 33;
    float *W = std + 33;
    float *b = W + 33 * 2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    /* precompute DFT cos/sin tables for 64-point rfft (33 bins) */
    const int N_FFT = 64;
    const int N_BINS = 33;
    float cos_tbl[33][64], sin_tbl[33][64];
    for (int k = 0; k < N_BINS; k++) {
        for (int n = 0; n < N_FFT; n++) {
            double ang = 2.0 * M_PI * k * n / N_FFT;
            cos_tbl[k][n] = cos(ang);
            sin_tbl[k][n] = -sin(ang);  // rfft uses exp(-i*ang)
        }
    }

    float signal[64];
    float real[33], imag[33], mag[33], feat[33];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* dequantize */
        for (int j = 0; j < 64; j++) signal[j] = xi[j] * (8.0f / 255.0f) - 4.0f;

        /* DFT magnitudes (rfft) */
        for (int b = 0; b < N_BINS; b++) {
            float re = 0.0f, im = 0.0f;
            for (int n = 0; n < N_FFT; n++) {
                re += signal[n] * cos_tbl[b][n];
                im += signal[n] * sin_tbl[b][n];
            }
            real[b] = re; imag[b] = im;
            mag[b] = sqrtf(re * re + im * im);
        }

        /* normalize */
        for (int b = 0; b < N_BINS; b++) feat[b] = (mag[b] - mean[b]) / std[b];

        /* linear scores */
        scores[0] = b[0]; scores[1] = b[1];
        for (int f = 0; f < N_BINS; f++) {
            scores[0] += feat[f] * W[f * 2 + 0];
            scores[1] += feat[f] * W[f * 2 + 1];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```