```hypothesis
Family: label-fm (Factorization Machine with low-rank pairwise interactions).
Why: The Adult dataset has known feature interactions (e.g., education-occupation, marital-status-relationship). A factorization machine captures all pairwise interactions with O(k*d) parameters, adding minimal inference cost over linear models. With embedding dimension k=4, we expect accuracy between label-linear (0.8524) and label-mlp16 (0.8591) at a cost closer to linear (~1000 Ir/item). If dev accuracy is ≤0.8524 or Ir/item >2000, the model does not meet its goal.
```

```python
"""Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encodes features like label-linear (ordinal z-scored, categorical one-hot).
Learns per-class linear weights and per-class per-feature embeddings (dim k).
Exports as lookup tables: int32 magic 0x464D4C31, d, C, k;
float32 bias[C], linear[d][256][C], emb[d][256][C][k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
# Hyperparameter grid for tuning split (last 20% of train.in)
K_GRID = [2, 4, 8]
LR_GRID = [1e-3, 3e-3]
L2_GRID = [1e-4, 1e-3]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def encode_features(X, types):
    """Return list of encoding matrices E_j (256 x D_j) and total D."""
    enc = []
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None]  # 256 x 1
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
        enc.append(E.astype(np.float32))
    return enc


def expand(X, enc):
    """Expand raw bytes (n x d) to expanded matrix (n x D)."""
    parts = [E[X[:, j]] for j, E in enumerate(enc)]
    return np.concatenate(parts, axis=1).astype(np.float32)


def softmax(S):
    S = S - S.max(axis=1, keepdims=True)
    P = np.exp(S)
    P /= P.sum(axis=1, keepdims=True)
    return P


def train_fm(X, y, C, k, lr, l2, batch, epochs, rng):
    """Train FM on expanded data X (n x D), y (n). Returns (b, W, V)."""
    n, D = X.shape
    # Parameters per class
    b = np.zeros(C, np.float32)
    W = np.zeros((C, D), np.float32)
    V = np.zeros((C, D, k), np.float32)
    # Adam state
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mV, vV = np.zeros_like(V), np.zeros_like(V)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            x, yy = X[idx], y[idx]
            B = len(yy)
            # Forward
            S = np.zeros((B, C), np.float32)
            for c in range(C):
                lin = x @ W[c] + b[c]
                xv = x @ V[c]  # B x k
                sum_sq = np.sum((x ** 2) @ (V[c] ** 2), axis=1)
                inter = 0.5 * (np.sum(xv ** 2, axis=1) - sum_sq)
                S[:, c] = lin + inter
            P = softmax(S)
            P[np.arange(B), yy] -= 1.0
            G = P / B  # dL/dS
            # Gradients
            for c in range(C):
                gc = G[:, c]
                # bias
                gb = gc.sum()
                # linear weights
                gW = x.T @ gc + l2 * W[c]
                # embeddings
                xv = x @ V[c]  # B x k
                # dI/dV = x.T @ (gc[:,None] * xv) - (x^2).T @ (gc[:,None] * V[c])
                gV = x.T @ (gc[:, None] * xv) - (x ** 2).T @ (gc[:, None] * V[c]) + l2 * V[c]
                # Adam updates
                t += 1
                # bias
                mb = beta1 * mb + (1 - beta1) * gb
                vb = beta2 * vb + (1 - beta2) * gb * gb
                mhat = mb / (1 - beta1 ** t)
                vhat = vb / (1 - beta2 ** t)
                b[c] -= lr * mhat / (np.sqrt(vhat) + eps)
                # W
                mW[c] = beta1 * mW[c] + (1 - beta1) * gW
                vW[c] = beta2 * vW[c] + (1 - beta2) * gW * gW
                mhat = mW[c] / (1 - beta1 ** t)
                vhat = vW[c] / (1 - beta2 ** t)
                W[c] -= lr * mhat / (np.sqrt(vhat) + eps)
                # V
                mV[c] = beta1 * mV[c] + (1 - beta1) * gV
                vV[c] = beta2 * vV[c] + (1 - beta2) * gV * gV
                mhat = mV[c] / (1 - beta1 ** t)
                vhat = vV[c] / (1 - beta2 ** t)
                V[c] -= lr * mhat / (np.sqrt(vhat) + eps)
    return b, W, V


def eval_fm(X, y, b, W, V):
    n, C = len(y), len(b)
    correct = 0
    for c in range(C):
        lin = X @ W[c] + b[c]
        xv = X @ V[c]
        sum_sq = np.sum((X ** 2) @ (V[c] ** 2), axis=1)
        inter = 0.5 * (np.sum(xv ** 2, axis=1) - sum_sq)
        S = lin + inter
        if c == 0:
            scores = S[:, None]
        else:
            scores = np.column_stack((scores, S))
    pred = scores.argmax(axis=1)
    return (pred == y).mean()


def build_tables(enc, b, W, V, d, C, k):
    """Build linear_table[d][256][C] and emb_table[d][256][C][k]."""
    linear_table = np.zeros((d, 256, C), np.float32)
    emb_table = np.zeros((d, 256, C, k), np.float32)
    # For each feature, compute contribution of each value
    off = 0
    for j, E in enumerate(enc):
        Dj = E.shape[1]
        Wj = W[:, off:off + Dj]  # C x Dj
        Vj = V[:, off:off + Dj, :]  # C x Dj x k
        # linear_table[j][v] = E[v] @ Wj.T -> (256, C)
        linear_table[j] = E @ Wj.T
        # emb_table[j][v] = E[v] @ Vj -> (256, C, k)
        # E is (256, Dj), Vj is (C, Dj, k) -> we want (256, C, k)
        for c in range(C):
            emb_table[j, :, c, :] = E @ Vj[c]  # (256, k)
        off += Dj
    return linear_table, emb_table


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    C = card["classes"]

    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # Encode using all training data
    enc = encode_features(X_raw, types)
    X_exp = expand(X_raw, enc)

    # Split: last 20% for tuning
    n = len(y)
    split = n - n // 5
    idx_train = np.arange(split)
    idx_tune = np.arange(split, n)

    X_tr, y_tr = X_exp[idx_train], y[idx_train]
    X_te, y_te = X_exp[idx_tune], y[idx_tune]

    # Grid search on tuning split
    best_acc = -1
    best_params = None
    best_model = None
    rng = np.random.default_rng(SEED)
    for k in K_GRID:
        for lr in LR_GRID:
            for l2 in L2_GRID:
                # Use fewer epochs for grid search
                b, W, V = train_fm(X_tr, y_tr, C, k, lr, l2, BATCH, 20, rng)
                acc = eval_fm(X_te, y_te, b, W, V)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (k, lr, l2)
                    best_model = (b.copy(), W.copy(), V.copy())

    # Retrain on full data with best params
    k, lr, l2 = best_params
    rng = np.random.default_rng(SEED)
    b, W, V = train_fm(X_exp, y, C, k, lr, l2, BATCH, MAX_EPOCHS, rng)

    # Build lookup tables
    linear_table, emb_table = build_tables(enc, b, W, V, d, C, k)

    # Write weights.bin
    MAGIC = 0x464D4C31  # 'FML1'
    out = struct.pack("<4i", MAGIC, d, C, k)
    out += b.astype("<f4").tobytes()
    out += linear_table.astype("<f4").tobytes()
    out += emb_table.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (original features). Output: 1 byte class index.
 * Weights format: int32 magic(0x464D4C31), d, C, k; float32 bias[C],
 * linear[d][256][C], emb[d][256][C][k]. */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], k = hd[3];
    if (C < 1 || C > 256 || k < 1 || k > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (C + (long)d * 256 * C + (long)d * 256 * C * k);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *emb = linear + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *sum_emb = malloc(sizeof(float) * C * k);
    float *sum_emb_sq = malloc(sizeof(float) * C * k);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        for (int c = 0; c < C; c++) {
            scores[c] = bias[c];
            for (int kk = 0; kk < k; kk++) {
                sum_emb[c * k + kk] = 0.0f;
                sum_emb_sq[c * k + kk] = 0.0f;
            }
        }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin_ptr = linear + ((long)j * 256 + v) * C;
            const float *emb_ptr = emb + ((long)j * 256 + v) * C * k;
            for (int c = 0; c < C; c++) {
                scores[c] += lin_ptr[c];
                for (int kk = 0; kk < k; kk++) {
                    float e = emb_ptr[c * k + kk];
                    sum_emb[c * k + kk] += e;
                    sum_emb_sq[c * k + kk] += e * e;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int kk = 0; kk < k; kk++) {
                float s = sum_emb[c * k + kk];
                inter += 0.5f * (s * s - sum_emb_sq[c * k + kk]);
            }
            scores[c] += inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(sum_emb); free(sum_emb_sq); free(scores);
    if (x) free(x);
    return 0;
}
```