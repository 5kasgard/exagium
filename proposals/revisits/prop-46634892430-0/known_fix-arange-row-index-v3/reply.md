```hypothesis
Factorization Machine (FM) with latent dim 8. FMs model all pairwise interactions via low-rank embeddings, which are crucial for categorical features in Adult (e.g., education × occupation). Inference is O(d·k) using the (sum v)^2 - sum v^2 trick, so it should be faster than label-mlp16 while capturing non-linearities that label-linear misses. If dev accuracy ≤ 0.8524 or Ir/item ≥ 2325, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy.
Encodes each byte value (0-255) per feature with a scalar weight and a k-dim latent vector.
Trains with SGD + momentum on logistic loss, L2 regularization.
Chooses k, lr, reg on last 20% of train (tuning split), then retrains on all train.
Exports: magic 0x464D3100, d, k, w0, w[d][256], V[d][256][k] (all float32)."""
import json, math, struct, sys

import numpy as np

SEED = 1
GRID = {
    'k': [4, 8, 16],
    'lr': [0.01, 0.005],
    'reg_w': [1e-4],
    'reg_v': [1e-4],
    'epochs': [15],
    'batch': [256],
    'momentum': [0.9],
}

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def fm_score(X, w0, w, V, k):
    """X: (n, d) uint8, returns scores (n,)"""
    n, d = X.shape
    # linear part
    lin = w0 + np.sum(w[np.arange(d), X.T], axis=0)  # (n,)
    # interaction part: 0.5 * sum_l ( (sum_j v_jl)^2 - sum_j v_jl^2 )
    # V shape (d, 256, k)
    # For each example, gather V[j, X_ij, :] -> (n, d, k)
    V_gather = V[np.arange(d)[:, None], X.T]  # (d, n, k)
    S = V_gather.sum(axis=0)          # (n, k)
    S_sq = (V_gather ** 2).sum(axis=0)  # (n, k)
    inter = 0.5 * np.sum(S * S - S_sq, axis=1)
    return lin + inter

def train_fm(X_tr, y_tr, X_val, y_val, k, lr, reg_w, reg_v, epochs, batch, momentum):
    n, d = X_tr.shape
    rng = np.random.default_rng(SEED)
    # init
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    V = rng.normal(0, 0.01, (d, 256, k)).astype(np.float32)
    # momentum buffers
    m_w0, m_w, m_V = 0.0, np.zeros_like(w), np.zeros_like(V)
    best_val_acc = -1.0
    best_params = None
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            Xb, yb = X_tr[idx], y_tr[idx]
            bsz = len(yb)
            # forward
            scores = fm_score(Xb, w0, w, V, k)
            probs = sigmoid(scores)
            grad = (probs - yb).astype(np.float32)  # (bsz,)
            # gradients
            # w0
            gw0 = grad.mean()
            # w: for each feature j, value v = Xb[:,j]
            gw = np.zeros_like(w)
            for j in range(d):
                vals = Xb[:, j]
                np.add.at(gw[j], vals, grad)
            gw /= bsz
            gw += reg_w * w
            # V: dV_jvl = grad_i * (S_l - v_jvl) for each example i
            gV = np.zeros_like(V)
            # compute S per example
            V_gather = V[np.arange(d)[:, None], Xb.T]  # (d, bsz, k)
            S = V_gather.sum(axis=0)  # (bsz, k)
            for j in range(d):
                vals = Xb[:, j]
                v_j = V[j, vals]  # (bsz, k)
                # grad_i * (S_i - v_j_i)
                delta = grad[:, None] * (S - v_j)  # (bsz, k)
                np.add.at(gV[j], vals, delta)
            gV /= bsz
            gV += reg_v * V
            # momentum update
            m_w0 = momentum * m_w0 + (1 - momentum) * gw0
            m_w = momentum * m_w + (1 - momentum) * gw
            m_V = momentum * m_V + (1 - momentum) * gV
            w0 -= lr * m_w0
            w -= lr * m_w
            V -= lr * m_V
        # validation accuracy
        val_scores = fm_score(X_val, w0, w, V, k)
        val_pred = (val_scores > 0).astype(np.int64)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = (w0.copy(), w.copy(), V.copy())
    return best_params

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    # split: last 20% for tuning
    n = len(y)
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    # grid search
    best_cfg = None
    best_val = -1.0
    for k in GRID['k']:
        for lr in GRID['lr']:
            for reg_w in GRID['reg_w']:
                for reg_v in GRID['reg_v']:
                    for epochs in GRID['epochs']:
                        for batch in GRID['batch']:
                            for momentum in GRID['momentum']:
                                params = train_fm(X_tr, y_tr, X_val, y_val, k, lr, reg_w, reg_v, epochs, batch, momentum)
                                w0, w, V = params
                                val_scores = fm_score(X_val, w0, w, V, k)
                                val_acc = ((val_scores > 0) == y_val).mean()
                                if val_acc > best_val:
                                    best_val = val_acc
                                    best_cfg = (k, lr, reg_w, reg_v, epochs, batch, momentum, params)
    # retrain on full data with best config
    k, lr, reg_w, reg_v, epochs, batch, momentum, _ = best_cfg
    w0, w, V = train_fm(X, y, X_val[:1], y_val[:1], k, lr, reg_w, reg_v, epochs, batch, momentum)
    # save weights
    magic = 0x464D3100
    out = struct.pack("<4i", magic, d, k, 0)  # last int unused (C=2 implicit)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (one per feature). Output: one byte class (0/1).
 * Weights format: magic(0x464D3100), d, k, _unused, w0, w[d][256], V[d][256][k] (all float32). */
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
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], k = hd[2];
    if (d <= 0 || k <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * d * 256 + 4L * d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }
    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *V = w + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *S = (float *)malloc(sizeof(float) * k);
    float *S_sq = (float *)malloc(sizeof(float) * k);
    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }
        // linear part
        float score = w0;
        for (int j = 0; j < d; j++) score += w[(long)j * 256 + xi[j]];
        // interaction part
        memset(S, 0, sizeof(float) * k);
        memset(S_sq, 0, sizeof(float) * k);
        for (int j = 0; j < d; j++) {
            const float *v = V + ((long)j * 256 + xi[j]) * k;
            for (int l = 0; l < k; l++) {
                float val = v[l];
                S[l] += val;
                S_sq[l] += val * val;
            }
        }
        float inter = 0.0f;
        for (int l = 0; l < k; l++) inter += S[l] * S[l] - S_sq[l];
        score += 0.5f * inter;
        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```