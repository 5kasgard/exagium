```hypothesis
Family: label-dft-linear. The normal signal is a stationary sinusoid; anomalies (spike, level shift, frequency change) manifest as distinct spectral deviations. A linear classifier on 32 DFT magnitudes (bins 0–31) captures these deviations with far fewer parameters than a raw-byte linear model. Inference cost: a fixed 32×64 DFT (≈4k FLOPs) plus a 64-weight dot product. If dev accuracy does not exceed label-linear, it suggests phase information or time-domain shape is critical for this anomaly type.
```

```python
"""label-dft-linear: linear classifier on DFT magnitudes of 64-sample windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
DFT_BINS = 32  # use first 32 DFT magnitudes (0..31)
MAGIC = 0x4C544644  # "DFTL" little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 64
    C = card["classes"]         # 2
    assert d == 64

    # read data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # dequantize: (byte/255)*8 - 4
    X = (X_bytes.astype(np.float64) / 255.0) * 8.0 - 4.0

    # precompute cos/sin tables for DFT bins 0..31, samples 0..63
    n_arr = np.arange(d, dtype=np.float64)
    k_arr = np.arange(DFT_BINS, dtype=np.float64)[:, None]
    angle = 2.0 * np.pi * k_arr * n_arr / d
    cos_tab = np.cos(angle)   # (32, 64)
    sin_tab = np.sin(angle)

    # compute DFT magnitudes for each window
    # X shape (n, 64) -> (n, 32, 64) broadcast? Better: matrix multiply.
    # Real part: X @ cos_tab.T  (n,32), Imag: X @ sin_tab.T
    re = X @ cos_tab.T
    im = X @ sin_tab.T
    mag = np.sqrt(re * re + im * im).astype(np.float32)  # (n, 32)

    Z = mag  # features
    k = Z.shape[1]  # 32

    rng = np.random.default_rng(SEED)
    # linear model: W (k, C), b (C)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights: magic, d_features, H, C, then W (k*C floats), b (C floats)
    out = struct.pack("<4i", MAGIC, DFT_BINS, 0, C)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-dft-linear inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: one-byte class (0/1) per record. */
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
    if (nw < 16 || hd[0] != 0x4C544644) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d_feat = hd[1], H = hd[2], C = hd[3];
    if (d_feat != 32 || H != 0 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + (long)d_feat * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W = (const float *)(hd + 4);
    const float *b = (const float *)(W + d_feat * C);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    /* precompute cos/sin tables for 32 bins x 64 samples */
    float cos_tab[32][64], sin_tab[32][64];
    for (int k = 0; k < 32; k++) {
        for (int n = 0; n < 64; n++) {
            double angle = 2.0 * M_PI * k * n / 64.0;
            cos_tab[k][n] = (float)cos(angle);
            sin_tab[k][n] = (float)sin(angle);
        }
    }

    float mag[32], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* dequantize and compute DFT magnitudes */
        for (int bin = 0; bin < 32; bin++) {
            float re = 0.0f, im = 0.0f;
            for (int n = 0; n < 64; n++) {
                float val = (xi[n] / 255.0f) * 8.0f - 4.0f;
                re += val * cos_tab[bin][n];
                im += val * sin_tab[bin][n];
            }
            mag[bin] = sqrtf(re * re + im * im);
        }

        /* linear classification */
        for (int c = 0; c < 2; c++) logits[c] = b[c];
        for (int f = 0; f < 32; f++) {
            float m = mag[f];
            logits[0] += m * W[f * 2 + 0];
            logits[1] += m * W[f * 2 + 1];
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```