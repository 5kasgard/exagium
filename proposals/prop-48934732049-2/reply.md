```hypothesis
Family: label-fm (Factorization Machine with rank-k embeddings).
Why: Adult has mixed ordinal/categorical features; FM captures pairwise interactions efficiently (O(k*d) inference) and often beats linear models on tabular data. With k=8 it adds ~1k parameters, keeping inference fast (target <1000 Ir/item). If dev accuracy ≤0.8524 or Ir/item >1500, the model does not meet the goal.
```

```python
"""Factorization Machine family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: int32 magic 0x464D31, d, k, C; float32 bias[C]; float32 table[d][256][C*(1+k)].
Table stores per-byte contributions: for each class c: linear weight, then k embedding values."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
CANDIDATE_K = [4, 8, 12]  # tuned on last 20% of train.in


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_encoding(X, types, fit=True, enc=None):
    """Return (enc_list, D) where enc_list per column:
       ordinal: (mean, std, feat_idx)
       categorical: {value: feat_idx}
    and total expanded dimension D."""
    if fit:
        enc = []
        D = 0
        for j, t in enumerate(types):
            v = X[:, j]
            if t == "ordinal":
                mu, sd = v.mean(), v.std() or 1.0
                enc.append(("ord", mu, sd, D))
                D += 1
            else:
                vals = np.unique(v)
                mapping = {val: D + i for i, val in enumerate(vals)}
                enc.append(("cat", mapping))
                D += len(vals)
        return enc, D
    else:
        return enc, sum((len(e[1]) if e[0]=="cat" else 1) for e in enc)


def expand(X, enc, D):
    n = X.shape[0]
    Z = np.zeros((n, D), dtype=np.float32)
    for j, e in enumerate(enc):
        if e[0] == "ord":
            _, mu, sd, idx = e
            Z[:, idx] = (X[:, j] - mu) / sd
        else:
            _, mapping = e
            for val, idx in mapping.items():
                Z[X[:, j] == val, idx] = 1.0
    return Z


def fm_forward(Z, w, V, b):
    """Z: (n, D), w: (D, C), V: (D, C, k), b: (C) -> scores (n, C)"""
    n, D = Z.shape
    C, k = w.shape[1], V.shape[2]
    linear = Z @ w + b  # (n, C)
    inter = np.zeros((n, C), dtype=np.float32)
    for c in range(C):
        # s = Z @ V[:,c,:]  (n, k)
        s = Z @ V[:, c, :]
        # sum of squares of s per sample
        s_sq = np.sum(s * s, axis=1)
        # sum over features of (z_i * V_i)^2
        z_sq = Z * Z  # (n, D)
        v_sq = V[:, c, :] ** 2  # (D, k)
        # (n, D) @ (D, k) -> (n, k) then sum over k
        zsq_vsq = z_sq @ v_sq  # (n, k)
        sum_zsq_vsq = np.sum(zsq_vsq, axis=1)
        inter[:, c] = 0.5 * (s_sq - sum_zsq_vsq)
    return linear + inter


def fm_backward(Z, y, w, V, b, probs):
    """Compute gradients for w, V, b given probs (n, C) from softmax."""
    n, D = Z.shape
    C, k = w.shape[1], V.shape[2]
    # dL/dscores = probs - onehot(y)
    grad_scores = probs.copy()
    grad_scores[np.arange(n), y] -= 1.0
    grad_scores /= n
    # gradients for linear part
    grad_w = Z.T @ grad_scores  # (D, C)
    grad_b = grad_scores.sum(axis=0)  # (C,)
    # gradients for interaction part
    grad_V = np.zeros((D, C, k), dtype=np.float32)
    for c in range(C):
        g = grad_scores[:, c]  # (n,)
        # s = Z @ V[:,c,:]  (n, k)
        s = Z @ V[:, c, :]
        # ds/dV = Z[:,:,None] * s[:,None,:]? Actually d(inter)/dV = 0.5 * (2 * Z.T @ (g[:,None] * s) - 2 * (Z*Z).T @ (g[:,None] * V))
        # Simplified: for each feature i, d inter_c / d V_{i,c,f} = g * (s_f * z_i - z_i^2 * V_{i,c,f})
        # So grad_V[i,c,f] = sum_n g_n * (s_{n,f} * z_{n,i} - z_{n,i}^2 * V_{i,c,f})
        # Vectorized:
        # term1: (Z.T @ (g[:,None] * s))  -> (D, k)
        term1 = Z.T @ (g[:, None] * s)
        # term2: (Z*Z).T @ (g[:,None] * V[:,c,:]) -> (D, k)
        term2 = (Z * Z).T @ (g[:, None] * V[:, c, :])
        grad_V[:, c, :] = term1 - term2
    return grad_w, grad_V, grad_b


def train_fm(Z, y, C, k, rng, n_epochs):
    D = Z.shape[1]
    # Xavier init
    w = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    V = (rng.uniform(-1, 1, (D, C, k)) * math.sqrt(6.0 / (D + k))).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [w, V, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = Z.shape[0]
    for _ in range(n_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            scores = fm_forward(z, w, V, b)
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            grad_w, grad_V, grad_b = fm_backward(z, yy, w, V, b, probs)
            grad_w += L2 * w
            grad_V += L2 * V
            grads = [grad_w, grad_V, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return w, V, b


def evaluate(Z, y, w, V, b):
    scores = fm_forward(Z, w, V, b)
    preds = scores.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    types = card["input"]["types"]
    d = card["input"]["bytes"]
    n = X.shape[0]
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    # Build encoding on training portion
    enc, D = build_encoding(X_train, types, fit=True)
    Z_train = expand(X_train, enc, D)
    Z_val = expand(X_val, enc, D)

    rng = np.random.default_rng(SEED)
    n_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / split))

    best_k, best_acc = CANDIDATE_K[0], -1.0
    for k in CANDIDATE_K:
        w, V, b = train_fm(Z_train, y_train, C, k, rng, n_epochs)
        acc = evaluate(Z_val, y_val, w, V, b)
        if acc > best_acc:
            best_acc, best_k = acc, k

    # Retrain on full data with best_k
    enc_full, D_full = build_encoding(X, types, fit=True)
    Z_full = expand(X, enc_full, D_full)
    rng = np.random.default_rng(SEED)
    n_epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    w, V, b = train_fm(Z_full, y, C, best_k, rng, n_epochs_full)

    # Build export tables: table[d][256][W] where W = C*(1+k)
    W = C * (1 + best_k)
    table = np.zeros((d, 256, W), dtype=np.float32)
    for j, e in enumerate(enc_full):
        if e[0] == "ord":
            _, mu, sd, idx = e
            for v in range(256):
                norm = (v - mu) / sd
                for c in range(C):
                    base = c * (1 + best_k)
                    table[j, v, base] = w[idx, c] * norm
                    for f in range(best_k):
                        table[j, v, base + 1 + f] = V[idx, c, f] * norm
        else:
            _, mapping = e
            for v in range(256):
                if v in mapping:
                    idx = mapping[v]
                    for c in range(C):
                        base = c * (1 + best_k)
                        table[j, v, base] = w[idx, c]
                        for f in range(best_k):
                            table[j, v, base + 1 + f] = V[idx, c, f]

    # Write weights.bin
    magic = 0x464D31  # "FM1"
    out = struct.pack("<4i", magic, d, best_k, C)
    out += b.astype("<f4").tobytes()
    out += table.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index).
 * Weights format: int32 magic(0x464D31), d, k, C; float32 bias[C];
 * float32 table[d][256][C*(1+k)] (row-major). */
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C < 1 || C > 256 || k < 1 || k > 64) { fprintf(stderr, "bad weights params\n"); return 3; }
    int W = C * (1 + k);
    long expected = 16L + 4L * C + 4L * d * 256 * W;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *table = (const float *)((const char *)bias + 4L * C);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *score = (float *)malloc(C * sizeof(float));
    float *sum_emb = (float *)malloc(C * k * sizeof(float));
    float *sum_emb_sq = (float *)malloc(C * k * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if ((int)rec_len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, rec_len, d); return 3; }

        for (int c = 0; c < C; c++) {
            score[c] = bias[c];
            for (int f = 0; f < k; f++) {
                sum_emb[c * k + f] = 0.0f;
                sum_emb_sq[c * k + f] = 0.0f;
            }
        }

        for (int j = 0; j < d; j++) {
            const float *row = table + ((long)j * 256 + xi[j]) * W;
            for (int c = 0; c < C; c++) {
                int base = c * (1 + k);
                score[c] += row[base];
                for (int f = 0; f < k; f++) {
                    float v = row[base + 1 + f];
                    sum_emb[c * k + f] += v;
                    sum_emb_sq[c * k + f] += v * v;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int f = 0; f < k; f++) {
                float s = sum_emb[c * k + f];
                inter += s * s - sum_emb_sq[c * k + f];
            }
            score[c] += 0.5f * inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(score); free(sum_emb); free(sum_emb_sq);
    return 0;
}
```