```hypothesis
The anomaly windows are 64-sample noisy sinusoids; anomalies are spikes, level shifts, or frequency changes.
A linear model on raw bytes (label-linear) cannot easily capture frequency changes. Computing a few DFT
coefficients (K=3..6) gives features that directly represent the sinusoidal content. Logistic regression on
these 2K-1 features should detect spectral deviations from a clean tone. Inference cost is ~64*K FLOPs per
item (K=4 → ~256 FLOPs), far below label-linear's 64*256=16384 table lookups. If dev accuracy does not
exceed label-linear or if inference time is not lower, the hypothesis fails.
```

```python
"""label-dft-linear: DFT features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (same as label-linear)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
# Candidate K values to try on tuning split (last 20% of train)
CANDIDATE_K = [3, 4, 5, 6]
MAGIC = 0x4446544C  # 'DFTL' little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_dft_features(X_uint8, K):
    """X_uint8: (n, 64) uint8. Returns (n, 2*K-1) float32 features."""
    n, d = X_uint8.shape
    assert d == 64
    # Dequantize to float32 in [-4, 4]
    X = (X_uint8.astype(np.float32) / 255.0) * 8.0 - 4.0
    # Precompute cos/sin tables for each k=0..K-1, n=0..63
    # For k=0: only real (sum), imag=0.
    # For k>=1: real = sum(x * cos), imag = -sum(x * sin)  (DFT convention exp(-2j pi k n / N))
    nfeat = 2 * K - 1
    feats = np.zeros((n, nfeat), dtype=np.float32)
    # k=0
    feats[:, 0] = X.sum(axis=1)
    # Precompute tables for k=1..K-1
    for k in range(1, K):
        angles = 2.0 * np.pi * k * np.arange(64, dtype=np.float32) / 64.0
        cos_t = np.cos(angles)
        sin_t = np.sin(angles)
        real = (X * cos_t).sum(axis=1)
        imag = -(X * sin_t).sum(axis=1)
        feats[:, 2*k - 1] = real
        feats[:, 2*k] = imag
    return feats


def train_logreg(Z, y, C, rng):
    """Z: (n, nfeat) float32, y: (n,) int64. Returns W (nfeat, C), b (C,) float32."""
    n, nfeat = Z.shape
    W = np.zeros((nfeat, C), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)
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
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            # Gradients
            grad_W = z.T @ grad + L2 * W
            grad_b = grad.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_all = len(y_all)
    tune_size = n_all // 5  # 20%
    train_X, tune_X = X_all[:-tune_size], X_all[-tune_size:]
    train_y, tune_y = y_all[:-tune_size], y_all[-tune_size:]

    rng = np.random.default_rng(SEED)
    best_K = CANDIDATE_K[0]
    best_acc = -1.0

    for K in CANDIDATE_K:
        nfeat = 2 * K - 1
        # Compute features
        train_feats = compute_dft_features(train_X, K)
        tune_feats = compute_dft_features(tune_X, K)
        # Normalize using train statistics
        mean = train_feats.mean(axis=0)
        std = train_feats.std(axis=0)
        std[std == 0] = 1.0
        train_feats = (train_feats - mean) / std
        tune_feats = (tune_feats - mean) / std
        # Train
        W, b = train_logreg(train_feats, train_y, C, np.random.default_rng(SEED))
        # Evaluate on tune
        scores = tune_feats @ W + b
        preds = scores.argmax(axis=1)
        acc = (preds == tune_y).mean()
        if acc > best_acc:
            best_acc = acc
            best_K = K

    # Retrain on all data with best_K
    K = best_K
    nfeat = 2 * K - 1
    all_feats = compute_dft_features(X_all, K)
    mean = all_feats.mean(axis=0)
    std = all_feats.std(axis=0)
    std[std == 0] = 1.0
    all_feats = (all_feats - mean) / std
    W, b = train_logreg(all_feats, y_all, C, np.random.default_rng(SEED))

    # Pack weights: magic, K, d, C, nfeat, mean[nfeat], std[nfeat], W[nfeat*C], b[C]
    out = struct.pack("<5i", MAGIC, K, d, C, nfeat)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()  # row-major (nfeat, C)
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-dft-linear inference: ./infer weights.bin in.rec N
 * Input: d=64 bytes per record. Output: one byte class (0/1). */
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
    if (nw < 20 || hd[0] != 0x4446544C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int K = hd[1], d = hd[2], C = hd[3], nfeat = hd[4];
    if (d != 64 || C != 2 || K < 3 || K > 6 || nfeat != 2*K - 1) {
        fprintf(stderr, "bad header values\n"); return 3;
    }
    long expected = 20 + 4L * (nfeat * 2 + nfeat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + nfeat;
    const float *W    = std + nfeat;      // row-major [nfeat][C]
    const float *b    = W + nfeat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * nfeat);
    float *scores = malloc(sizeof(float) * C);

    // Precompute cos/sin tables for each k=1..K-1
    float *cos_t = malloc(sizeof(float) * (K-1) * 64);
    float *sin_t = malloc(sizeof(float) * (K-1) * 64);
    for (int k = 1; k < K; k++) {
        for (int n = 0; n < 64; n++) {
            float angle = 2.0f * 3.14159265358979323846f * k * n / 64.0f;
            cos_t[(k-1)*64 + n] = cosf(angle);
            sin_t[(k-1)*64 + n] = sinf(angle);
        }
    }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Dequantize to float in [-4, 4]
        float sum = 0.0f;
        for (int j = 0; j < d; j++) {
            sum += (xi[j] / 255.0f) * 8.0f - 4.0f;
        }
        feat[0] = sum;

        // k=1..K-1
        for (int kk = 1; kk < K; kk++) {
            float real = 0.0f, imag = 0.0f;
            const float *ct = cos_t + (kk-1)*64;
            const float *st = sin_t + (kk-1)*64;
            for (int j = 0; j < d; j++) {
                float val = (xi[j] / 255.0f) * 8.0f - 4.0f;
                real += val * ct[j];
                imag += val * st[j];
            }
            feat[2*kk - 1] = real;
            feat[2*kk] = -imag;  // DFT convention exp(-2j pi k n / N)
        }

        // Normalize
        for (int f = 0; f < nfeat; f++) {
            feat[f] = (feat[f] - mean[f]) / std[f];
        }

        // Linear layer
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < nfeat; f++) {
            float v = feat[f];
            for (int c = 0; c < C; c++) scores[c] += v * W[f*C + c];
        }

        // Softmax + argmax
        float maxs = scores[0];
        for (int c = 1; c < C; c++) if (scores[c] > maxs) maxs = scores[c];
        float sum_exp = 0.0f;
        for (int c = 0; c < C; c++) {
            scores[c] = expf(scores[c] - maxs);
            sum_exp += scores[c];
        }
        unsigned char best = 0;
        float best_prob = scores[0] / sum_exp;
        for (int c = 1; c < C; c++) {
            float p = scores[c] / sum_exp;
            if (p > best_prob) { best_prob = p; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```