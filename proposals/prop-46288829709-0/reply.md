```hypothesis
Family: label-fm (factorization machine with class-specific embeddings).
Why: Adult has 6 ordinal and 8 categorical features; pairwise interactions between categorical values are known to help. A shallow FM adds a shared quadratic term per class with low-rank embeddings (K=4), capturing cross-feature effects at ~10× the linear FLOPs but far below an MLP. The model is trained with Adam on the full 80%/20% tuning split to pick K, then refit on all data.
Failure signal: If dev accuracy ≤ 0.8524 (linear) or Ir/item > 2000, the family does not meet the goal.
```

```python
"""Factorization Machine for tabular label tasks (adult).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encodes ordinal as z-scored scalars, categorical as one-hot (256 per column).
FM: per-class linear weights + per-class low-rank embeddings (size K).
Interaction per class: 0.5 * ( (sum v_i x_i)^2 - sum (v_i^2 x_i^2) ).
Tunes K ∈ {2,4,8} on last 20% of train.in (file order), then retrains on all.
Exports: magic 0x464D4C31, d_ord=6, d_cat=8, K, C=2; ordinal mean/std; linear & embeddings for ordinal (6) and categorical (8×256); bias."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 0.01, 1e-4, 256, 20
K_CANDIDATES = [2, 4, 8]

# column indices from the card's types array
ORD_IDX = [0, 2, 4, 10, 11, 12]
CAT_IDX = [1, 3, 5, 6, 7, 8, 9, 13]
D_ORD, D_CAT = len(ORD_IDX), len(CAT_IDX)
C = 2  # classes


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def load_data(card_path, data_path, key_path):
    card = json.load(open(card_path))
    X = np.frombuffer(b"".join(records(data_path)), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(key_path)], dtype=np.int64)
    return X, y


def split_tuning(X, y):
    n = X.shape[0]
    cut = int(0.8 * n)
    return X[:cut], y[:cut], X[cut:], y[cut:]


def init_params(K, rng):
    # ordinal: (D_ord, C), (D_ord, C, K)
    W_ord = np.zeros((D_ORD, C), np.float32)
    V_ord = (rng.normal(0, 0.01, (D_ORD, C, K))).astype(np.float32)
    # categorical: (D_cat, 256, C), (D_cat, 256, C, K)
    W_cat = np.zeros((D_CAT, 256, C), np.float32)
    V_cat = (rng.normal(0, 0.01, (D_CAT, 256, C, K))).astype(np.float32)
    bias = np.zeros(C, np.float32)
    return W_ord, V_ord, W_cat, V_cat, bias


def forward(X, W_ord, V_ord, W_cat, V_cat, bias, ord_mean, ord_std):
    n = X.shape[0]
    scores = np.zeros((n, C), np.float32)
    # linear part
    for c in range(C):
        scores[:, c] = bias[c]
    # ordinal
    for idx, col in enumerate(ORD_IDX):
        z = (X[:, col].astype(np.float32) - ord_mean[idx]) / ord_std[idx]
        for c in range(C):
            scores[:, c] += z * W_ord[idx, c]
    # categorical
    for idx, col in enumerate(CAT_IDX):
        cats = X[:, col]
        for c in range(C):
            scores[:, c] += W_cat[idx, cats, c]
    # interaction per class
    for c in range(C):
        emb_sum = np.zeros((n, V_ord.shape[2]), np.float32)
        emb_sq_sum = np.zeros((n, V_ord.shape[2]), np.float32)
        # ordinal
        for idx, col in enumerate(ORD_IDX):
            z = (X[:, col].astype(np.float32) - ord_mean[idx]) / ord_std[idx]
            v = V_ord[idx, c]  # (K,)
            emb_sum += z[:, None] * v
            emb_sq_sum += (z[:, None] ** 2) * (v * v)
        # categorical
        for idx, col in enumerate(CAT_IDX):
            cats = X[:, col]
            v = V_cat[idx, cats, c]  # (n, K)
            emb_sum += v
            emb_sq_sum += v * v
        inter = 0.5 * np.sum(emb_sum * emb_sum - emb_sq_sum, axis=1)
        scores[:, c] += inter
    return scores


def softmax_cross_entropy_grad(scores, y):
    # scores (n, C), y (n,)
    n = scores.shape[0]
    max_s = scores.max(axis=1, keepdims=True)
    exp_s = np.exp(scores - max_s)
    probs = exp_s / exp_s.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n  # gradient w.r.t scores


def train_one(X_tr, y_tr, X_val, y_val, K, rng):
    # compute ordinal stats on training set
    ord_mean = np.zeros(D_ORD, np.float32)
    ord_std = np.ones(D_ORD, np.float32)
    for idx, col in enumerate(ORD_IDX):
        vals = X_tr[:, col].astype(np.float64)
        ord_mean[idx] = vals.mean()
        ord_std[idx] = vals.std() or 1.0

    W_ord, V_ord, W_cat, V_cat, bias = init_params(K, rng)
    params = [W_ord, V_ord, W_cat, V_cat, bias]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    n = X_tr.shape[0]
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            scores = forward(xb, W_ord, V_ord, W_cat, V_cat, bias, ord_mean, ord_std)
            grad_scores = softmax_cross_entropy_grad(scores, yb)  # (b, C)

            # gradients
            b = xb.shape[0]
            g_bias = grad_scores.sum(axis=0)

            g_W_ord = np.zeros_like(W_ord)
            g_V_ord = np.zeros_like(V_ord)
            g_W_cat = np.zeros_like(W_cat)
            g_V_cat = np.zeros_like(V_cat)

            # linear gradients
            for c in range(C):
                g = grad_scores[:, c]  # (b,)
                # ordinal
                for idx, col in enumerate(ORD_IDX):
                    z = (xb[:, col].astype(np.float32) - ord_mean[idx]) / ord_std[idx]
                    g_W_ord[idx, c] += np.dot(g, z)
                # categorical
                for idx, col in enumerate(CAT_IDX):
                    cats = xb[:, col]
                    np.add.at(g_W_cat[idx, :, c], cats, g)

            # interaction gradients
            for c in range(C):
                g = grad_scores[:, c]  # (b,)
                emb_sum = np.zeros((b, K), np.float32)
                # ordinal
                for idx, col in enumerate(ORD_IDX):
                    z = (xb[:, col].astype(np.float32) - ord_mean[idx]) / ord_std[idx]
                    v = V_ord[idx, c]
                    emb_sum += z[:, None] * v
                # categorical
                for idx, col in enumerate(CAT_IDX):
                    cats = xb[:, col]
                    emb_sum += V_cat[idx, cats, c]

                # d_interaction/d_emb_sum = emb_sum
                # d_interaction/d_v = g * emb_sum * x_i
                # For ordinal: x_i = z
                for idx, col in enumerate(ORD_IDX):
                    z = (xb[:, col].astype(np.float32) - ord_mean[idx]) / ord_std[idx]
                    g_V_ord[idx, c] += (g[:, None] * emb_sum * z[:, None]).sum(axis=0)
                # For categorical: x_i = 1
                for idx, col in enumerate(CAT_IDX):
                    cats = xb[:, col]
                    # g_V_cat[idx, cats, c] += g[:, None] * emb_sum
                    for k in range(K):
                        np.add.at(g_V_cat[idx, :, c, k], cats, g * emb_sum[:, k])

            # L2 regularization on linear weights only (not embeddings)
            g_W_ord += L2 * W_ord
            g_W_cat += L2 * W_cat

            grads = [g_W_ord, g_V_ord, g_W_cat, g_V_cat, g_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] *= 0.9; m[i] += 0.1 * gr
                v[i] *= 0.999; v[i] += 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # validation accuracy
    val_scores = forward(X_val, W_ord, V_ord, W_cat, V_cat, bias, ord_mean, ord_std)
    val_pred = val_scores.argmax(axis=1)
    acc = (val_pred == y_val).mean()
    return acc, (W_ord, V_ord, W_cat, V_cat, bias, ord_mean, ord_std)


def main():
    card_path, data_path, key_path, out_path = sys.argv[1:]
    X, y = load_data(card_path, data_path, key_path)
    X_tr, y_tr, X_val, y_val = split_tuning(X, y)

    best_K = K_CANDIDATES[0]
    best_acc = -1.0
    best_params = None
    for K in K_CANDIDATES:
        rng = np.random.default_rng(SEED + K)
        acc, params = train_one(X_tr, y_tr, X_val, y_val, K, rng)
        if acc > best_acc:
            best_acc = acc
            best_K = K
            best_params = params

    # retrain on full data with best_K
    rng = np.random.default_rng(SEED + best_K)
    ord_mean = np.zeros(D_ORD, np.float32)
    ord_std = np.ones(D_ORD, np.float32)
    for idx, col in enumerate(ORD_IDX):
        vals = X[:, col].astype(np.float64)
        ord_mean[idx] = vals.mean()
        ord_std[idx] = vals.std() or 1.0

    W_ord, V_ord, W_cat, V_cat, bias = init_params(best_K, rng)
    params = [W_ord, V_ord, W_cat, V_cat, bias]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    n = X.shape[0]
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            scores = forward(xb, W_ord, V_ord, W_cat, V_cat, bias, ord_mean, ord_std)
            grad_scores = softmax_cross_entropy_grad(scores, yb)

            b = xb.shape[0]
            g_bias = grad_scores.sum(axis=0)
            g_W_ord = np.zeros_like(W_ord)
            g_V_ord = np.zeros_like(V_ord)
            g_W_cat = np.zeros_like(W_cat)
            g_V_cat = np.zeros_like(V_cat)

            for c in range(C):
                g = grad_scores[:, c]
                for idx_o, col in enumerate(ORD_IDX):
                    z = (xb[:, col].astype(np.float32) - ord_mean[idx_o]) / ord_std[idx_o]
                    g_W_ord[idx_o, c] += np.dot(g, z)
                for idx_c, col in enumerate(CAT_IDX):
                    cats = xb[:, col]
                    np.add.at(g_W_cat[idx_c, :, c], cats, g)

            for c in range(C):
                g = grad_scores[:, c]
                emb_sum = np.zeros((b, best_K), np.float32)
                for idx_o, col in enumerate(ORD_IDX):
                    z = (xb[:, col].astype(np.float32) - ord_mean[idx_o]) / ord_std[idx_o]
                    v = V_ord[idx_o, c]
                    emb_sum += z[:, None] * v
                for idx_c, col in enumerate(CAT_IDX):
                    cats = xb[:, col]
                    emb_sum += V_cat[idx_c, cats, c]

                for idx_o, col in enumerate(ORD_IDX):
                    z = (xb[:, col].astype(np.float32) - ord_mean[idx_o]) / ord_std[idx_o]
                    g_V_ord[idx_o, c] += (g[:, None] * emb_sum * z[:, None]).sum(axis=0)
                for idx_c, col in enumerate(CAT_IDX):
                    cats = xb[:, col]
                    for k in range(best_K):
                        np.add.at(g_V_cat[idx_c, :, c, k], cats, g * emb_sum[:, k])

            g_W_ord += L2 * W_ord
            g_W_cat += L2 * W_cat

            grads = [g_W_ord, g_V_ord, g_W_cat, g_V_cat, g_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] *= 0.9; m[i] += 0.1 * gr
                v[i] *= 0.999; v[i] += 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights.bin
    # header: magic, d_ord, d_cat, K, C
    hdr = struct.pack("<5i", 0x464D4C31, D_ORD, D_CAT, best_K, C)
    # ordinal mean, std
    ord_bytes = np.stack([ord_mean, ord_std], axis=1).astype("<f4").tobytes()
    # ordinal linear (D_ord, C) and embedding (D_ord, C, K)
    W_ord_bytes = W_ord.astype("<f4").tobytes()
    V_ord_bytes = V_ord.astype("<f4").tobytes()
    # categorical linear (D_cat, 256, C) and embedding (D_cat, 256, C, K)
    W_cat_bytes = W_cat.astype("<f4").tobytes()
    V_cat_bytes = V_cat.astype("<f4").tobytes()
    # bias
    bias_bytes = bias.astype("<f4").tobytes()
    open(out_path, "wb").write(hdr + ord_bytes + W_ord_bytes + V_ord_bytes + W_cat_bytes + V_cat_bytes + bias_bytes)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for adult (label-fm).
 * ./infer weights.bin in.rec N
 * Input record: 14 bytes (6 ordinal, 8 categorical).
 * Output: one byte class index per record (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int D_ORD = hd[1], D_CAT = hd[2], K = hd[3], C = hd[4];
    if (D_ORD != 6 || D_CAT != 8 || C != 2 || K < 1 || K > 8) { fprintf(stderr, "bad header dims\n"); return 3; }

    float *ptr = (float *)(hd + 5);
    long expected = 20
        + 2L * D_ORD * 4                    /* ord mean, std */
        + (long)D_ORD * C * 4               /* W_ord */
        + (long)D_ORD * C * K * 4           /* V_ord */
        + (long)D_CAT * 256 * C * 4         /* W_cat */
        + (long)D_CAT * 256 * C * K * 4     /* V_cat */
        + (long)C * 4;                      /* bias */
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    float *ord_mean = ptr; ptr += D_ORD;
    float *ord_std  = ptr; ptr += D_ORD;
    float *W_ord = ptr; ptr += (long)D_ORD * C;
    float *V_ord = ptr; ptr += (long)D_ORD * C * K;
    float *W_cat = ptr; ptr += (long)D_CAT * 256 * C;
    float *V_cat = ptr; ptr += (long)D_CAT * 256 * C * K;
    float *bias  = ptr;

    /* column indices from card */
    const int ord_idx[6] = {0, 2, 4, 10, 11, 12};
    const int cat_idx[8] = {1, 3, 5, 6, 7, 8, 9, 13};

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = (float *)malloc(C * K * sizeof(float));
    float *emb_sq_sum = (float *)malloc(C * K * sizeof(float));
    float score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 14) { fprintf(stderr, "item %ld is %u bytes, not 14\n", i, k); return 3; }

        for (int c = 0; c < C; c++) {
            score[c] = bias[c];
            for (int kk = 0; kk < K; kk++) {
                emb_sum[c * K + kk] = 0.0f;
                emb_sq_sum[c * K + kk] = 0.0f;
            }
        }

        /* ordinal features */
        for (int o = 0; o < D_ORD; o++) {
            float z = (xi[ord_idx[o]] - ord_mean[o]) / ord_std[o];
            for (int c = 0; c < C; c++) {
                score[c] += z * W_ord[o * C + c];
                float *v = V_ord + (o * C + c) * K;
                for (int kk = 0; kk < K; kk++) {
                    float vv = v[kk];
                    emb_sum[c * K + kk] += z * vv;
                    emb_sq_sum[c * K + kk] += z * z * vv * vv;
                }
            }
        }

        /* categorical features */
        for (int ct = 0; ct < D_CAT; ct++) {
            int cat = xi[cat_idx[ct]];
            for (int c = 0; c < C; c++) {
                score[c] += W_cat[(ct * 256 + cat) * C + c];
                float *v = V_cat + ((ct * 256 + cat) * C + c) * K;
                for (int kk = 0; kk < K; kk++) {
                    float vv = v[kk];
                    emb_sum[c * K + kk] += vv;
                    emb_sq_sum[c * K + kk] += vv * vv;
                }
            }
        }

        /* interaction per class */
        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int kk = 0; kk < K; kk++) {
                float s = emb_sum[c * K + kk];
                inter += s * s - emb_sq_sum[c * K + kk];
            }
            score[c] += 0.5f * inter;
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```