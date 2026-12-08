```hypothesis
We propose a Factorization Machine family "label-fm". FMs capture pairwise feature interactions via low-rank embeddings, which are crucial for tabular data with mixed categorical/ordinal features. The Adult dataset has 14 such features; FMs model interactions effectively while remaining fast (O(d*K) per item). We expect it to beat label-linear (0.8524) on dev accuracy. If dev accuracy does not exceed label-linear by at least 0.5% (i.e., <0.857), the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Uses Adam on logistic loss.
Hyperparameters chosen on last 20% of train.in (file order), then retrained on all.
Weights format: magic 0x464D3130, d, K, C; float32 bias, W[d][256], V[d][256][K]."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid for tuning
K_CHOICES = [4, 8, 16]
LR_CHOICES = [0.01, 0.03]
EPOCHS_CHOICES = [10, 20]
BATCH = 64
L2 = 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def fm_forward(X, W, V, bias):
    """X: (n, d) uint8 indices. Returns logits (n,)."""
    n, d = X.shape
    K = V.shape[2]
    # linear part
    lin = bias + np.sum(W[np.arange(d), X], axis=1)  # (n,)
    # interaction part: 0.5 * sum_k ( (sum_j v_jk)^2 - sum_j v_jk^2 )
    # For each sample, gather embeddings for each feature: (n, d, K)
    emb = V[np.arange(d), X]  # (n, d, K)
    sum_emb = np.sum(emb, axis=1)  # (n, K)
    sum_emb_sq = np.sum(emb * emb, axis=1)  # (n, K)
    inter = 0.5 * np.sum(sum_emb * sum_emb - sum_emb_sq, axis=1)
    return lin + inter


def train_fm(X, y, K, lr, epochs, rng):
    n, d = X.shape
    # Initialize parameters
    W = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)
    bias = np.float32(0.0)
    # Adam state
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mV, vV = np.zeros_like(V), np.zeros_like(V)
    mb, vb = np.float32(0.0), np.float32(0.0)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            # Forward
            logits = fm_forward(xb, W, V, bias)
            p = sigmoid(logits)
            grad_logit = (p - yb).astype(np.float32)  # (B,)
            # Gradients
            # bias
            g_bias = np.mean(grad_logit)
            # linear weights
            gW = np.zeros_like(W)
            for j in range(d):
                vals = xb[:, j]
                np.add.at(gW[j], vals, grad_logit)
            gW /= len(yb)
            gW += L2 * W
            # embeddings
            gV = np.zeros_like(V)
            # For each sample, compute sum_emb and then gradient for each feature
            emb = V[np.arange(d), xb]  # (B, d, K)
            sum_emb = np.sum(emb, axis=1)  # (B, K)
            for j in range(d):
                vals = xb[:, j]
                v_j = V[j, vals]  # (B, K)
                # grad for this feature: grad_logit[:, None] * (sum_emb - v_j)
                grad = grad_logit[:, None] * (sum_emb - v_j)  # (B, K)
                np.add.at(gV[j], vals, grad)
            gV /= len(yb)
            gV += L2 * V
            # Adam updates
            t += 1
            # bias
            mb = beta1 * mb + (1 - beta1) * g_bias
            vb = beta2 * vb + (1 - beta2) * (g_bias * g_bias)
            mb_hat = mb / (1 - beta1 ** t)
            vb_hat = vb / (1 - beta2 ** t)
            bias -= lr * mb_hat / (np.sqrt(vb_hat) + eps)
            # W
            mW = beta1 * mW + (1 - beta1) * gW
            vW = beta2 * vW + (1 - beta2) * (gW * gW)
            mW_hat = mW / (1 - beta1 ** t)
            vW_hat = vW / (1 - beta2 ** t)
            W -= lr * mW_hat / (np.sqrt(vW_hat) + eps)
            # V
            mV = beta1 * mV + (1 - beta1) * gV
            vV = beta2 * vV + (1 - beta2) * (gV * gV)
            mV_hat = mV / (1 - beta1 ** t)
            vV_hat = vV / (1 - beta2 ** t)
            V -= lr * mV_hat / (np.sqrt(vV_hat) + eps)
    return W, V, bias


def evaluate(X, y, W, V, bias):
    logits = fm_forward(X, W, V, bias)
    preds = (logits > 0).astype(np.int64)
    return np.mean(preds == y)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # Tuning split: last 20%
    split = int(0.8 * n)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_model = None
    for K in K_CHOICES:
        for lr in LR_CHOICES:
            for epochs in EPOCHS_CHOICES:
                # Train on tuning train split
                W, V, bias = train_fm(X_train, y_train, K, lr, epochs, rng)
                acc = evaluate(X_val, y_val, W, V, bias)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (K, lr, epochs)
                    best_model = (W.copy(), V.copy(), bias)
    print(f"Best tuning acc: {best_acc:.4f} with K={best_params[0]}, lr={best_params[1]}, epochs={best_params[2]}", file=sys.stderr)
    # Retrain on full data with best hyperparameters
    K, lr, epochs = best_params
    rng = np.random.default_rng(SEED)
    W, V, bias = train_fm(X, y, K, lr, epochs, rng)
    # Write weights
    d = X.shape[1]
    C = card["classes"]
    magic = 0x464D3130  # "FM10"
    out = struct.pack("<4i", magic, d, K, C)
    out += np.array([bias], dtype=np.float32).tobytes()
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (feature indices). Output: one byte class (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || K <= 0 || d > 256 || K > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16L + 4L + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    const float *bias = (const float *)(hd + 4);
    const float *W = bias + 1;
    const float *V = W + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * K);
    float *sum_emb_sq = malloc(sizeof(float) * K);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float lin = bias[0];
        for (int kk = 0; kk < K; kk++) { sum_emb[kk] = 0.0f; sum_emb_sq[kk] = 0.0f; }
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            lin += W[(long)j * 256 + v];
            const float *vj = V + ((long)j * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) {
                float e = vj[kk];
                sum_emb[kk] += e;
                sum_emb_sq[kk] += e * e;
            }
        }
        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) inter += sum_emb[kk] * sum_emb[kk] - sum_emb_sq[kk];
        inter *= 0.5f;
        float score = lin + inter;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```