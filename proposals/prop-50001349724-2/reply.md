```hypothesis
Family: label-dct — logistic regression on the first K DCT-II coefficients of each 64-sample window.
Why: The signal is a noisy sinusoid; DCT concentrates its energy in few low-frequency coefficients. Anomalies (spikes, level shifts, frequency changes) perturb specific spectral bands, making them more linearly separable than raw samples. The transform is fixed, so inference is a small dense matrix-vector multiply (K×64) plus a linear layer.
Failure signal: If dev accuracy ≤ label-linear (≈90% expected), the spectral features add no value; if inference cost exceeds 2× label-linear, the trade-off is poor.
```
```python
"""label-dct: logistic regression on first K DCT-II coefficients of 64-sample windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy. Chooses K on last 20% of train.in, retrains on all.
Weights format (little-endian):
  magic(0x44435431) int32, d=64, K, C=2
  float32 cos_basis[K][64]  (scaled DCT-II basis vectors for k=0..K-1)
  float32 mean[K], std[K]   (per-coefficient standardization)
  float32 W[K][C], b[C]     (logistic regression weights)"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
CANDIDATE_K = [8, 12, 16, 20, 24, 32]  # tuned on validation split
MAGIC = 0x44435431  # 'DCT1'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dct2_basis(d, K):
    """Return (K, d) array of scaled DCT-II basis vectors for k=0..K-1."""
    n = np.arange(d) + 0.5
    basis = np.zeros((K, d), dtype=np.float32)
    for k in range(K):
        scale = math.sqrt(2.0 / d) if k > 0 else math.sqrt(1.0 / d)
        basis[k] = scale * np.cos(math.pi * k * n / d)
    return basis.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    C = card["classes"]
    assert C == 2

    # load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # convert bytes to float in [-4, 4] (inverse of (x+4)/8*255)
    X = (X_bytes.astype(np.float32) / 255.0 * 8.0 - 4.0)

    # split: last 20% for validation
    val_size = n // 5
    tr_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    # precompute full DCT basis once
    full_basis = dct2_basis(d, d)  # (64, 64)

    # project all data onto full basis
    Z_full = X_tr @ full_basis.T  # (n_tr, 64)
    Z_val_full = X_val @ full_basis.T

    # standardize per coefficient on training set
    mean = Z_full.mean(axis=0)
    std = Z_full.std(axis=0)
    std[std == 0] = 1.0

    best_K, best_acc = CANDIDATE_K[0], -1.0
    rng = np.random.default_rng(SEED)

    for K in CANDIDATE_K:
        Z_tr = (Z_full[:, :K] - mean[:K]) / std[:K]
        Z_val = (Z_val_full[:, :K] - mean[:K]) / std[:K]
        n_tr, k = Z_tr.shape

        # logistic regression (Adam)
        W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
        b = np.zeros(C, np.float32)
        params = [W, b]
        state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
        t = 0

        for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))):
            order = rng.permutation(n_tr)
            for s in range(0, n_tr, BATCH):
                idx = order[s:s + BATCH]
                z, yy = Z_tr[idx], y_tr[idx]
                logits = z @ W + b
                logits -= logits.max(axis=1, keepdims=True)
                probs = np.exp(logits)
                probs /= probs.sum(axis=1, keepdims=True)
                probs[np.arange(len(yy)), yy] -= 1.0
                g = (probs / len(yy)).astype(np.float32)
                grads = [z.T @ g + L2 * W, g.sum(0)]
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m, v = state[i]
                    m *= 0.9; m += 0.1 * gr
                    v *= 0.999; v += 0.001 * gr * gr
                    p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

        # validation accuracy
        val_logits = Z_val @ W + b
        val_pred = val_logits.argmax(axis=1)
        acc = (val_pred == y_val).mean()
        if acc > best_acc:
            best_acc, best_K = acc, K

    # retrain on all data with best_K
    Z_all = (X @ full_basis.T[:, :best_K] - mean[:best_K]) / std[:best_K]
    n_all, k = Z_all.shape
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n_all))):
        order = rng.permutation(n_all)
        for s in range(0, n_all, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_all[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    basis_K = full_basis[:best_K]  # (K, 64)
    out = struct.pack("<4i", MAGIC, d, best_K, C)
    out += basis_K.astype("<f4").tobytes()
    out += mean[:best_K].astype("<f4").tobytes()
    out += std[:best_K].astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-dct inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (quantized samples). Output record: 1 byte (class 0/1).
 * Weights layout (little-endian):
 *   int32 magic(0x44435431), d=64, K, C=2
 *   float32 basis[K][64]   -- scaled DCT-II basis rows for k=0..K-1
 *   float32 mean[K], std[K]
 *   float32 W[K][2], b[2]  -- logistic regression weights */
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
    if (nw < 16 || hd[0] != 0x44435431) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || C != 2 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)K * d + 2L * K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *basis = (const float *)(hd + 4);
    const float *mean = basis + (long)K * d;
    const float *std  = mean + K;
    const float *W    = std + K;
    const float *b    = W + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *coeff = malloc(sizeof(float) * K);
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // convert bytes to float [-4,4] and compute first K DCT coefficients
        for (int kk = 0; kk < K; kk++) {
            float sum = 0.0f;
            const float *row = basis + (long)kk * d;
            for (int j = 0; j < d; j++) {
                float val = (xi[j] / 255.0f) * 8.0f - 4.0f;
                sum += val * row[j];
            }
            coeff[kk] = (sum - mean[kk]) / std[kk];
        }

        // logistic regression
        logits[0] = b[0]; logits[1] = b[1];
        for (int kk = 0; kk < K; kk++) {
            float c = coeff[kk];
            logits[0] += c * W[(long)kk * C + 0];
            logits[1] += c * W[(long)kk * C + 1];
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```