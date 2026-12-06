```hypothesis
Family: label-fm (Factorization Machine with class-specific embeddings).
Why: Adult has 14 mixed ordinal/categorical features; pairwise interactions capture non-additive effects (e.g., education × occupation) that linear models miss. Class-specific embeddings of dim k=4 add only ~140 KB and ~700 FLOPs/item, keeping inference fast while boosting accuracy over label-linear.
Failure: If dev accuracy ≤ 0.8524 (label-linear) or inference cost > 2× label-linear, the model does not justify its complexity.
```

```python
"""Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports: magic 0x464D3231, d, C, k; float32 linear[d][256][C], embed[C][d][256][k]."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid (tuned on last 20% of train.in)
K_CHOICES = [2, 4, 8]
LR_CHOICES = [0.01, 0.03, 0.1]
L2 = 1e-4
BATCH = 64
GRID_EPOCHS = 10
FINAL_EPOCHS = 30
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(scores, y):
    # scores (B, C), y (B,)
    B, C = scores.shape
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    probs = exp / exp.sum(axis=1, keepdims=True)
    grad = probs.copy()
    grad[np.arange(B), y] -= 1.0
    grad /= B
    return grad, probs

def train_fm(X, y, C, k, lr, epochs, rng):
    n, d = X.shape
    # Initialize weights
    W = (rng.normal(0, 0.01, (d, 256, C))).astype(np.float32)
    V = (rng.normal(0, 0.01, (C, d, 256, k))).astype(np.float32)
    # Adam state
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(idx)
            # Forward
            # Linear scores
            lin = np.zeros((B, C), np.float32)
            for j in range(d):
                lin += W[j, xb[:, j], :]   # (B, C)
            # Interaction scores per class
            inter = np.zeros((B, C), np.float32)
            for c in range(C):
                emb = V[c, np.arange(d), xb.T, :]   # (d, B, k)
                sum_emb = emb.sum(axis=0)           # (B, k)
                sum_sq = (emb ** 2).sum(axis=0)     # (B, k)
                inter[:, c] = 0.5 * ((sum_emb ** 2 - sum_sq).sum(axis=1))
            scores = lin + inter
            # Loss gradient
            grad_scores, _ = softmax_cross_entropy_grad(scores, yb)
            # Backward: linear weights
            for j in range(d):
                np.add.at(W[j], xb[:, j], grad_scores)
            # Backward: embeddings
            for c in range(C):
                g = grad_scores[:, c]               # (B,)
                emb = V[c, np.arange(d), xb.T, :]   # (d, B, k)
                sum_emb = emb.sum(axis=0)           # (B, k)
                for j in range(d):
                    vj = emb[j]                     # (B, k)
                    # dI/dv = sum_emb - vj
                    grad_v = (sum_emb - vj) * g[:, None]   # (B, k)
                    np.add.at(V[c, j], xb[:, j], grad_v)
            # L2 regularization gradients
            grad_W = L2 * W
            grad_V = L2 * V
            # Adam update
            t += 1
            for param, grad, m, v in [(W, grad_W, m_W, v_W), (V, grad_V, m_V, v_V)]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return W, V

def evaluate(X, y, W, V, C):
    n, d = X.shape
    correct = 0
    for s in range(0, n, 1024):
        xb = X[s:s+1024]
        yb = y[s:s+1024]
        B = len(xb)
        lin = np.zeros((B, C), np.float32)
        for j in range(d):
            lin += W[j, xb[:, j], :]
        inter = np.zeros((B, C), np.float32)
        for c in range(C):
            emb = V[c, np.arange(d), xb.T, :]
            sum_emb = emb.sum(axis=0)
            sum_sq = (emb ** 2).sum(axis=0)
            inter[:, c] = 0.5 * ((sum_emb ** 2 - sum_sq).sum(axis=1))
        pred = (lin + inter).argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    n = len(X)
    split = int(0.8 * n)
    idx_train, idx_val = np.arange(split), np.arange(split, n)
    X_train, y_train = X[idx_train], y[idx_train]
    X_val, y_val = X[idx_val], y[idx_val]

    rng = np.random.default_rng(SEED)
    best_acc, best_cfg, best_weights = -1, None, None
    for k in K_CHOICES:
        for lr in LR_CHOICES:
            rng_cfg = np.random.default_rng(SEED + k * 100 + int(lr * 1000))
            W, V = train_fm(X_train, y_train, C, k, lr, GRID_EPOCHS, rng_cfg)
            acc = evaluate(X_val, y_val, W, V, C)
            if acc > best_acc:
                best_acc, best_cfg, best_weights = acc, (k, lr), (W, V)
    # Retrain on full data with best config
    k, lr = best_cfg
    rng_final = np.random.default_rng(SEED + 999)
    W, V = train_fm(X, y, C, k, lr, FINAL_EPOCHS, rng_final)

    # Write weights
    out = struct.pack("<5i", 0x464D3231, d, C, k, 0)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (one per feature). Output: one byte class index. */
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
    uint8_t *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D3231) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], k = hd[3];
    if (d <= 0 || C <= 0 || k <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t lin_sz = (size_t)d * 256 * C;
    size_t emb_sz = (size_t)C * d * 256 * k;
    if (nw != 20 + 4 * (lin_sz + emb_sz)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(wb + 20);
    const float *V = W + lin_sz;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * k);
    float *sum_sq  = malloc(sizeof(float) * k);
    float *scores  = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        /* Linear part */
        for (int c = 0; c < C; c++) scores[c] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *wj = W + ((size_t)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += wj[c];
        }
        /* Interaction part per class */
        for (int c = 0; c < C; c++) {
            for (int f = 0; f < k; f++) { sum_emb[f] = 0.0f; sum_sq[f] = 0.0f; }
            for (int j = 0; j < d; j++) {
                const float *vj = V + ((size_t)((c * d + j) * 256 + xi[j]) * k);
                for (int f = 0; f < k; f++) {
                    float val = vj[f];
                    sum_emb[f] += val;
                    sum_sq[f]  += val * val;
                }
            }
            float inter = 0.0f;
            for (int f = 0; f < k; f++) inter += sum_emb[f] * sum_emb[f] - sum_sq[f];
            scores[c] += 0.5f * inter;
        }
        /* Argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```