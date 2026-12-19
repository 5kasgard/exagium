```hypothesis
Family: label-dft-linear. The data are quantized noisy sinusoids; anomalies (spike, level shift, frequency change)
manifest as distinct changes in the low‑frequency DFT spectrum. A linear classifier on the first 16 DFT magnitudes
captures these changes with very few parameters (16 weights + bias) and extremely fast inference (only 64×16
multiply‑adds per item). If dev accuracy does not exceed label‑linear or if inference cost per item is higher,
the hypothesis is disproven.
```
```python
"""label-dft-linear: linear classifier on low‑frequency DFT magnitudes of dequantized 64‑sample windows.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format (little‑endian):
  uint32 magic 0x4446544C ('DFTL')
  int32  K (number of DFT bins, fixed 16)
  float32 mean[K], std[K], weight[K], bias
"""
import json, math, struct, sys

import numpy as np

SEED = 1
K = 16                 # number of DFT bins (0..K-1)
LR = 0.05              # learning rate
L2 = 1e-4              # L2 regularization
BATCH = 128
EPOCHS = 200
VAL_FRACTION = 0.2     # last 20% for validation (card's tuning split)

rng = np.random.default_rng(SEED)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(X_uint8):
    # (x+4)/8*255 -> x = (byte/255)*8 - 4
    return (X_uint8.astype(np.float32) / 255.0) * 8.0 - 4.0

def dft_features(X_float):
    # X_float: (n, 64)
    # Use real FFT, take magnitudes of first K bins
    spec = np.fft.rfft(X_float, axis=1)   # (n, 33)
    mags = np.abs(spec[:, :K])            # (n, K)
    return mags

def normalize(feats, mean=None, std=None):
    if mean is None:
        mean = feats.mean(axis=0)
        std = feats.std(axis=0)
        std[std == 0] = 1.0
    return (feats - mean) / std, mean, std

def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))

def train_logreg(X, y, val_X, val_y, mean, std):
    n, d = X.shape
    w = rng.normal(0, 0.01, d).astype(np.float32)
    b = np.float32(0.0)
    v_w = np.zeros_like(w)
    v_b = np.float32(0.0)
    best_acc = -1.0
    best_w, best_b = w.copy(), b

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for i in range(0, n, BATCH):
            idx = order[i:i+BATCH]
            xb, yb = X[idx], y[idx]
            scores = xb @ w + b
            probs = sigmoid(scores)
            grad = probs - yb
            gw = (xb.T @ grad) / len(yb) + L2 * w
            gb = grad.mean()
            v_w = 0.9 * v_w + 0.1 * gw
            v_b = 0.9 * v_b + 0.1 * gb
            w -= LR * v_w
            b -= LR * v_b

        # validation accuracy
        val_scores = val_X @ w + b
        val_pred = (val_scores > 0).astype(np.int64)
        acc = (val_pred == val_y).mean()
        if acc > best_acc:
            best_acc = acc
            best_w, best_b = w.copy(), b

    return best_w, best_b

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 64
    C = card["classes"]         # 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # dequantize and compute DFT features
    X_float = dequantize(X_bytes)
    feats = dft_features(X_float)   # (n, K)

    # split: last 20% for validation (file order)
    n = len(y)
    split = int(n * (1 - VAL_FRACTION))
    tr_feats, val_feats = feats[:split], feats[split:]
    tr_y, val_y = y[:split], y[split:]

    # normalize on training portion
    tr_feats_n, mean, std = normalize(tr_feats)
    val_feats_n, _, _ = normalize(val_feats, mean, std)

    # train on training portion with validation monitoring
    w, b = train_logreg(tr_feats_n, tr_y, val_feats_n, val_y, mean, std)

    # retrain on full dataset with same hyperparameters (using full mean/std)
    full_feats_n, full_mean, full_std = normalize(feats)
    # one more pass on full data (few epochs) to adapt to full statistics
    w_full = rng.normal(0, 0.01, K).astype(np.float32)
    b_full = np.float32(0.0)
    v_w = np.zeros_like(w_full)
    v_b = np.float32(0.0)
    for epoch in range(50):
        order = rng.permutation(n)
        for i in range(0, n, BATCH):
            idx = order[i:i+BATCH]
            xb, yb = full_feats_n[idx], y[idx]
            scores = xb @ w_full + b_full
            probs = sigmoid(scores)
            grad = probs - yb
            gw = (xb.T @ grad) / len(yb) + L2 * w_full
            gb = grad.mean()
            v_w = 0.9 * v_w + 0.1 * gw
            v_b = 0.9 * v_b + 0.1 * gb
            w_full -= LR * v_w
            b_full -= LR * v_b

    # save weights
    magic = 0x4446544C  # 'DFTL'
    out = struct.pack("<2i", magic, K)
    out += full_mean.astype("<f4").tobytes()
    out += full_std.astype("<f4").tobytes()
    out += w_full.astype("<f4").tobytes()
    out += struct.pack("<f", b_full)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-dft-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (quantized samples). Output record: 1 byte (class 0/1).
 * Weights format: uint32 magic 0x4446544C, int32 K, float32 mean[K], std[K], weight[K], bias.
 * DFT computed on the fly for first K bins (N=64 fixed). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | (uint32_t)wb[3]<<24;
    if (magic != 0x4446544C) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t K = *(int32_t*)(wb+4);
    if (K != 16) { fprintf(stderr, "unexpected K=%d\n", K); return 3; }
    size_t expected = 8 + 4*K*3 + 4;  // magic+K + mean+std+weight + bias
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float*)(wb + 8);
    const float *std  = mean + K;
    const float *weight = std + K;
    const float bias = *(const float*)(weight + K);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    /* Precompute cos/sin tables for N=64, bins 0..K-1 */
    float cos_tbl[16][64], sin_tbl[16][64];
    for (int k = 0; k < K; k++) {
        for (int n = 0; n < 64; n++) {
            double angle = 2.0 * M_PI * k * n / 64.0;
            cos_tbl[k][n] = cos(angle);
            sin_tbl[k][n] = sin(angle);
        }
    }

    float xf[64];
    float mags[16];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        /* dequantize: (byte/255)*8 - 4 */
        for (int j = 0; j < 64; j++) xf[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        /* DFT magnitudes for bins 0..K-1 */
        for (int b = 0; b < K; b++) {
            float re = 0.0f, im = 0.0f;
            for (int n = 0; n < 64; n++) {
                re += xf[n] * cos_tbl[b][n];
                im += xf[n] * sin_tbl[b][n];
            }
            mags[b] = sqrtf(re*re + im*im);
        }

        /* normalize and linear score */
        float score = bias;
        for (int b = 0; b < K; b++) {
            float norm = (mags[b] - mean[b]) / std[b];
            score += weight[b] * norm;
        }

        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```