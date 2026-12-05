```hypothesis
Family: label-fm (multiclass Factorization Machine with latent dimension k=4).
Why: Optdigits pixels exhibit local pairwise interactions (strokes, loops) that a linear model cannot capture. An FM models all pairwise interactions with O(k·d) parameters, adding non-linear capacity while keeping inference fast (≈10·64·k multiply-adds). With k=4 we expect dev accuracy >0.965 and instruction count between label-linear (5k) and label-mlp16 (8.7k).
Failure signal: dev accuracy ≤ 0.9613 (linear baseline) or Ir/item > 10000.
```

```python
"""Factorization Machine for multiclass label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes ordinal features by z-scoring (per-byte lookup). Trains with Adam,
selects latent dimension k on the last 20% of train.in (tuning split), then
retrains on all data. Exports weights as:
  int32 magic=0x464D3100, d, C, k
  float32 mean[d], std[d]
  per class: float32 bias, linear[d], latent[d][k] (row-major)"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
CANDIDATE_K = [2, 4, 6]  # tuned on validation split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode_features(X, types):
    """Return normalized X (n,d) and per-feature mean, std (for ordinal)."""
    n, d = X.shape
    means = np.zeros(d, np.float32)
    stds = np.ones(d, np.float32)
    Z = np.empty_like(X, dtype=np.float32)
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            means[j], stds[j] = mu, sd
            Z[:, j] = (v - mu) / sd
        else:
            # not used in this task
            Z[:, j] = v
    return Z, means, stds


def init_params(d, C, k, rng):
    """Initialize FM parameters for all classes."""
    # bias: (C,), linear: (C,d), latent: (C,d,k)
    bias = np.zeros(C, np.float32)
    linear = rng.normal(0, 0.01, (C, d)).astype(np.float32)
    latent = rng.normal(0, 0.01, (C, d, k)).astype(np.float32)
    return bias, linear, latent


def fm_scores(X, bias, linear, latent):
    """X: (n,d) normalized. Returns scores (n,C)."""
    n, d = X.shape
    C, _, k = latent.shape
    scores = np.empty((n, C), np.float32)
    for c in range(C):
        # linear part
        s = bias[c] + X @ linear[c]
        # factorization part
        if k > 0:
            # compute (V_c * X) for each factor: (n,k)
            VX = X @ latent[c]  # (n,k)
            # compute (V_c^2 * X^2) for each factor
            V2 = latent[c] ** 2
            X2 = X ** 2
            VX2 = X2 @ V2  # (n,k)
            s += 0.5 * np.sum(VX * VX - VX2, axis=1)
        scores[:, c] = s
    return scores


def softmax_grad(scores, y):
    """scores (n,C), y (n,) int. Returns gradient (n,C)."""
    n = scores.shape[0]
    max_s = scores.max(axis=1, keepdims=True)
    exp_s = np.exp(scores - max_s)
    probs = exp_s / exp_s.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n


def train_fm(X, y, C, k, rng, n_samples=SAMPLES):
    n, d = X.shape
    bias, linear, latent = init_params(d, C, k, rng)
    params = [bias, linear, latent]
    shapes = [p.shape for p in params]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(n_samples / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            scores = fm_scores(xb, bias, linear, latent)
            grad_scores = softmax_grad(scores, yb)  # (B,C)
            # gradients
            g_bias = grad_scores.sum(axis=0)  # (C,)
            g_linear = grad_scores.T @ xb     # (C,d)
            g_latent = np.zeros_like(latent)
            if k > 0:
                # VX = xb @ latent[c]  (B,k)
                # dL/dV = (grad_scores[:,c][:,None] * (VX - xb * V_c))^T @ xb? Let's derive properly.
                # For each class c, factor f:
                # s_c = 0.5 * sum_f ( (sum_i V_{cif} x_i)^2 - sum_i V_{cif}^2 x_i^2 )
                # ds_c/dV_{cjf} = (sum_i V_{cif} x_i) * x_j - V_{cjf} x_j^2
                # = x_j * (VX_{cf} - V_{cjf} x_j)
                # So gradient for latent[c,j,f] = sum_b grad_scores[b,c] * x_b[j] * (VX[b,f] - latent[c,j,f] * x_b[j])
                for c in range(C):
                    VX = xb @ latent[c]  # (B,k)
                    for f in range(k):
                        # (B,) * (B,) * (B,) -> (B,)
                        g = grad_scores[:, c] * xb * (VX[:, f:f+1] - latent[c, :, f:f+1] * xb)
                        g_latent[c, :, f] = g.sum(axis=0)
            # L2 regularization
            g_bias += L2 * bias
            g_linear += L2 * linear
            g_latent += L2 * latent
            grads = [g_bias, g_linear, g_latent]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] *= 0.9; m[i] += 0.1 * gr
                v[i] *= 0.999; v[i] += 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return bias, linear, latent


def evaluate(X, y, bias, linear, latent):
    scores = fm_scores(X, bias, linear, latent)
    pred = scores.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    types = card["input"]["types"]

    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)

    # split: last 20% for validation (tuning), first 80% for training
    split = int(0.8 * n)
    X_train_raw, y_train = X_raw[:split], y[:split]
    X_val_raw, y_val = X_raw[split:], y[split:]

    # encode on training split only
    X_train, means, stds = encode_features(X_train_raw, types)
    X_val = (X_val_raw.astype(np.float32) - means) / stds

    rng = np.random.default_rng(SEED)
    best_k, best_acc = CANDIDATE_K[0], -1.0
    for k in CANDIDATE_K:
        b, lin, lat = train_fm(X_train, y_train, C, k, rng)
        acc = evaluate(X_val, y_val, b, lin, lat)
        if acc > best_acc:
            best_acc, best_k = acc, k

    # retrain on full data with best_k
    X_full, means, stds = encode_features(X_raw, types)
    b, lin, lat = train_fm(X_full, y, C, best_k, rng)

    # write weights.bin
    magic = 0x464D3100  # 'FM1\0'
    header = struct.pack("<4i", magic, d, C, best_k)
    body = means.astype("<f4").tobytes() + stds.astype("<f4").tobytes()
    for c in range(C):
        body += np.array([b[c]], "<f4").tobytes()
        body += lin[c].astype("<f4").tobytes()
        body += lat[c].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for multiclass label tasks.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (pixels). Output: one byte class index. */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], k = hd[3];
    if (d != 64 || C != 10 || k < 0 || k > 8) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected_floats = 2L * d + C * (1L + d + d * k);
    if (nw != 16 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *mean = p; p += d;
    const float *std  = p; p += d;
    const float *bias = p; p += C;
    const float *linear = p; p += C * d;
    const float *latent = p;  // C * d * k

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(d * sizeof(float));
    float *scores = malloc(C * sizeof(float));
    float *VX = k ? malloc(k * sizeof(float)) : NULL;
    float *VX2 = k ? malloc(k * sizeof(float)) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }
        for (int j = 0; j < d; j++) xnorm[j] = (xi[j] - mean[j]) / std[j];

        for (int c = 0; c < C; c++) {
            float s = bias[c];
            for (int j = 0; j < d; j++) s += linear[c * d + j] * xnorm[j];
            if (k) {
                // compute VX[f] = sum_j latent[c,j,f] * xnorm[j]
                // compute VX2[f] = sum_j latent[c,j,f]^2 * xnorm[j]^2
                for (int f = 0; f < k; f++) { VX[f] = 0.0f; VX2[f] = 0.0f; }
                for (int j = 0; j < d; j++) {
                    float xj = xnorm[j];
                    float xj2 = xj * xj;
                    for (int f = 0; f < k; f++) {
                        float v = latent[(c * d + j) * k + f];
                        VX[f] += v * xj;
                        VX2[f] += v * v * xj2;
                    }
                }
                for (int f = 0; f < k; f++) s += 0.5f * (VX[f] * VX[f] - VX2[f]);
            }
            scores[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```