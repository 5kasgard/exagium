```hypothesis
We propose a Factorization Machine (FM) family "label-fm". FMs capture pairwise feature interactions via low-rank embeddings, which are crucial for tabular data like Adult where interactions between categorical features (e.g., education and occupation) are predictive. With a small latent dimension (k=8), the model remains fast at inference (O(d*k) per item) while exceeding linear accuracy. If dev accuracy does not beat label-linear (0.8524) or inference cost exceeds label-linear significantly, the approach fails.
```

```python
"""Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes ordinal as normalized scalar, categorical as one-hot per training value.
Trains FM with Adam (binary cross-entropy), tunes k and lr on last 20% of train.in,
then retrains on all data. Exports per-feature lookup tables for fast inference."""
import json, math, struct, sys

import numpy as np

SEED = 1
K_CHOICES = [4, 8, 16]
LR_CHOICES = [0.01, 0.03]
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
SAMPLES_PER_EPOCH = 600000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_fm(Z, y, k, lr, l2, batch, max_epochs, seed):
    n, D = Z.shape
    rng = np.random.default_rng(seed)
    w0 = 0.0
    w = np.zeros(D, dtype=np.float32)
    V = rng.normal(0, 0.01, (D, k)).astype(np.float32)
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            Zb = Z[idx]
            yb = y[idx]
            linear = Zb @ w
            V_part = Zb @ V
            V_sq_part = (Zb**2) @ (V**2)
            inter = 0.5 * np.sum(V_part**2 - V_sq_part, axis=1)
            logits = w0 + linear + inter
            sig = 1.0 / (1.0 + np.exp(-logits))
            g = sig - yb.astype(np.float32)
            g_mean = g.mean()
            w0_grad = g_mean
            w_grad = (Zb.T @ g) / len(yb) + l2 * w
            h = (Zb**2).T @ g
            V_grad = (Zb.T @ (g[:, None] * V_part)) - h[:, None] * V
            V_grad = V_grad / len(yb) + l2 * V
            t += 1
            m_w0 = beta1 * m_w0 + (1 - beta1) * w0_grad
            v_w0 = beta2 * v_w0 + (1 - beta2) * w0_grad * w0_grad
            w0 -= lr * (m_w0 / (1 - beta1**t)) / (np.sqrt(v_w0 / (1 - beta2**t)) + eps)
            m_w = beta1 * m_w + (1 - beta1) * w_grad
            v_w = beta2 * v_w + (1 - beta2) * w_grad * w_grad
            w -= lr * (m_w / (1 - beta1**t)) / (np.sqrt(v_w / (1 - beta2**t)) + eps)
            m_V = beta1 * m_V + (1 - beta1) * V_grad
            v_V = beta2 * v_V + (1 - beta2) * V_grad * V_grad
            V -= lr * (m_V / (1 - beta1**t)) / (np.sqrt(v_V / (1 - beta2**t)) + eps)
    return w0, w, V


def build_encoding(card, X):
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    feature_info = []
    total_units = 0
    for j, t in enumerate(types):
        if t == "ordinal":
            vals = X[:, j].astype(np.float64)
            mu = vals.mean()
            sd = vals.std()
            if sd == 0:
                sd = 1.0
            norm = (np.arange(256) - mu) / sd
            idx = total_units
            total_units += 1
            feature_info.append(("ordinal", idx, norm))
        else:
            unique_vals = np.unique(X[:, j])
            if 255 not in unique_vals:
                unique_vals = np.append(unique_vals, 255)
            unique_vals.sort()
            cat_to_idx = {v: total_units + i for i, v in enumerate(unique_vals)}
            mapping = np.full(256, -1, dtype=np.int32)
            for v in unique_vals:
                mapping[v] = cat_to_idx[v]
            total_units += len(unique_vals)
            feature_info.append(("categorical", mapping, None))
    return feature_info, total_units


def encode_data(X, feature_info, D):
    n = X.shape[0]
    Z = np.zeros((n, D), dtype=np.float32)
    for j, info in enumerate(feature_info):
        if info[0] == "ordinal":
            _, idx, norm = info
            Z[:, idx] = norm[X[:, j]].astype(np.float32)
        else:
            _, mapping, _ = info
            idxs = mapping[X[:, j]]
            for i in range(n):
                Z[i, idxs[i]] = 1.0
    return Z


def evaluate(w0, w, V, Z, y):
    linear = Z @ w
    V_part = Z @ V
    V_sq_part = (Z**2) @ (V**2)
    inter = 0.5 * np.sum(V_part**2 - V_sq_part, axis=1)
    logits = w0 + linear + inter
    preds = (logits > 0).astype(np.int64)
    return np.mean(preds == y)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    feature_info, D = build_encoding(card, X_train)
    Z_train = encode_data(X_train, feature_info, D)
    Z_tune = encode_data(X_tune, feature_info, D)

    best_acc = -1.0
    best_params = None
    for k in K_CHOICES:
        for lr in LR_CHOICES:
            w0, w, V = train_fm(Z_train, y_train, k, lr, L2, BATCH, MAX_EPOCHS, SEED)
            acc = evaluate(w0, w, V, Z_tune, y_tune)
            if acc > best_acc:
                best_acc = acc
                best_params = (k, lr)
    print(f"Best k={best_params[0]}, lr={best_params[1]}, tune acc={best_acc:.4f}", file=sys.stderr)

    feature_info_full, D_full = build_encoding(card, X)
    Z_full = encode_data(X, feature_info_full, D_full)
    k_best, lr_best = best_params
    w0, w, V = train_fm(Z_full, y, k_best, lr_best, L2, BATCH, MAX_EPOCHS, SEED)

    d = card["input"]["bytes"]
    k = k_best
    T_linear = np.zeros((d, 256), dtype=np.float32)
    T_embed = np.zeros((d, 256, k), dtype=np.float32)
    for j, info in enumerate(feature_info_full):
        if info[0] == "ordinal":
            _, idx, norm = info
            for v in range(256):
                val = norm[v]
                T_linear[j, v] = w[idx] * val
                T_embed[j, v, :] = V[idx] * val
        else:
            _, mapping, _ = info
            for v in range(256):
                idx = mapping[v]
                T_linear[j, v] = w[idx]
                T_embed[j, v, :] = V[idx]

    magic = 0x464D4C31  # 'FML1'
    C = card["classes"]
    out = struct.pack("<4i", magic, d, k, C)
    out += T_linear.astype("<f4").tobytes()
    out += T_embed.astype("<f4").tobytes()
    out += np.array([w0], dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: one byte class index (0 or 1). */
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
    int d = hd[1], k = hd[2], C = hd[3];
    if (C != 2 || k < 1 || d < 1 || nw != 16 + 4L * ((long)d * 256 * (1 + k) + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T_linear = (const float *)(hd + 4);
    const float *T_embed = T_linear + (long)d * 256;
    const float bias = T_embed[(long)d * 256 * k][0];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *embed_sum = calloc(k, sizeof(float));
    float *embed_sum_sq = calloc(k, sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        float linear_sum = 0.0f;
        memset(embed_sum, 0, k * sizeof(float));
        memset(embed_sum_sq, 0, k * sizeof(float));
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            linear_sum += T_linear[(long)j * 256 + v];
            const float *emb = T_embed + ((long)j * 256 + v) * k;
            for (int f = 0; f < k; f++) {
                float val = emb[f];
                embed_sum[f] += val;
                embed_sum_sq[f] += val * val;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < k; f++) {
            float s = embed_sum[f];
            inter += s * s - embed_sum_sq[f];
        }
        inter *= 0.5f;
        float logit = bias + linear_sum + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(embed_sum);
    free(embed_sum_sq);
    return 0;
}
```