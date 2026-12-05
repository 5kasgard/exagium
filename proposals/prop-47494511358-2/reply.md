```hypothesis
Family: label-fm (Factorization Machine for tabular data).
Why: FM captures pairwise feature interactions with low-rank embeddings, which is crucial for adult where interactions (e.g., education x occupation) matter. It beats linear models (label-linear) and is cheaper than MLP/GBDT because inference is O(d*k) with d=14, k=8 (~1000 FLOPs) vs MLP's O(d*hidden). The embedding approach naturally handles the 255-bin quantization and unseen category (255) per feature.
Failure: If dev accuracy <= 0.8524 (label-linear) or inference cost > label-mlp16, the model does not meet the goal.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes each of the 14 columns as a field with 256 categories (0-255).
Learns: bias w0, linear weights w[14][256], embeddings V[14][256][k] (k=8).
Adam lr=0.01, L2=1e-4, batch=64, epochs=20. Hyperparameters chosen on last 20% tuning split.
Exported weights: magic 0x464D3130, d, k, C; float32 w0, w[d*256], V[d*256*k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
K_CHOICES = [4, 8]
LR_CHOICES = [0.01, 0.03]
L2 = 1e-4
BATCH = 64
GRID_EPOCHS = 5
FINAL_EPOCHS = 20
TUNING_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def fm_forward(X, w0, w, V, k):
    """X: (n, d) uint8. Returns logits (n,)."""
    n, d = X.shape
    # linear part
    lin = w0 + np.sum(w[np.arange(d), X.T], axis=0)  # (n,)
    # pairwise via factorization trick
    # embeddings: (n, d, k)
    emb = V[np.arange(d), X.T].transpose(1, 0, 2)  # (n, d, k)
    sum_e = emb.sum(axis=1)        # (n, k)
    sum_sq = (emb ** 2).sum(axis=1)  # (n, k)
    pair = 0.5 * np.sum(sum_e ** 2 - sum_sq, axis=1)  # (n,)
    return lin + pair

def train_fm(X_tr, y_tr, X_val, y_val, k, lr, epochs, rng):
    n, d = X_tr.shape
    # init
    w0 = 0.0
    w = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)
    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            # forward
            logits = fm_forward(Xb, w0, w, V, k)
            sig = 1.0 / (1.0 + np.exp(-logits))
            grad_logit = (sig - yb).astype(np.float32)  # (B,)
            # gradients
            g_w0 = grad_logit.mean()
            # linear weights
            g_w = np.zeros_like(w)
            for f in range(d):
                vals = Xb[:, f]
                np.add.at(g_w[f], vals, grad_logit)
            g_w /= len(yb)
            g_w += L2 * w
            # embeddings
            g_V = np.zeros_like(V)
            emb = V[np.arange(d), Xb.T].transpose(1, 0, 2)  # (B, d, k)
            sum_e = emb.sum(axis=1)  # (B, k)
            # d(pairwise)/d e_f = sum_e - e_f
            for f in range(d):
                e_f = emb[:, f, :]  # (B, k)
                grad_e = grad_logit[:, None] * (sum_e - e_f)  # (B, k)
                vals = Xb[:, f]
                for i in range(k):
                    np.add.at(g_V[f, :, i], vals, grad_e[:, i])
            g_V /= len(yb)
            g_V += L2 * V
            # Adam update
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            w0 -= lr * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            w -= lr * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)
            # V
            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            V -= lr * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)
    # validation accuracy
    logits_val = fm_forward(X_val, w0, w, V, k)
    pred_val = (logits_val > 0).astype(np.int64)
    acc = (pred_val == y_val).mean()
    return w0, w, V, acc

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 14
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # split last 20% for tuning
    split = int(n * (1 - TUNING_FRAC))
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_k, best_lr = 8, 0.01
    # grid search
    for k in K_CHOICES:
        for lr in LR_CHOICES:
            w0, w, V, acc = train_fm(X_tr, y_tr, X_val, y_val, k, lr, GRID_EPOCHS, rng)
            if acc > best_acc:
                best_acc = acc
                best_k, best_lr = k, lr
                best_params = (w0, w, V)
    print(f"Tuning: best k={best_k}, lr={best_lr}, val_acc={best_acc:.4f}", file=sys.stderr)
    # retrain on full data
    w0, w, V, _ = train_fm(X, y, X_val, y_val, best_k, best_lr, FINAL_EPOCHS, rng)
    # save weights
    magic = 0x464D3130  # "FM10"
    C = 2
    header = struct.pack("<4i", magic, d, best_k, C)
    # w0, w, V as float32 little-endian
    out = header
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes (d=14); output is one byte class index (0 or 1).
 * Weights format: magic 0x464D3130, int32 d, k, C; float32 w0, w[d*256], V[d*256*k]. */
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
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || d != 14 || k <= 0 || k > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 * (1 + k));
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *V = w + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char pred;
    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }
        float logit = w0;
        // linear part
        for (int f = 0; f < d; f++) {
            logit += w[f * 256 + xi[f]];
        }
        // pairwise via factorization trick
        float sum_e[64] = {0}, sum_sq[64] = {0};
        for (int f = 0; f < d; f++) {
            const float *v = V + ((long)f * 256 + xi[f]) * k;
            for (int j = 0; j < k; j++) {
                float val = v[j];
                sum_e[j] += val;
                sum_sq[j] += val * val;
            }
        }
        float pair = 0.0f;
        for (int j = 0; j < k; j++) {
            pair += sum_e[j] * sum_e[j] - sum_sq[j];
        }
        logit += 0.5f * pair;
        pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```