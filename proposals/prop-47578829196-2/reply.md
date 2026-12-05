```hypothesis
A factorization machine (FM) with a small latent dimension (K=8) captures pairwise feature interactions
between the 6 ordinal and 8 categorical fields, which a linear model misses. The FM is trained with
Adam on the full feature set (one-hot categoricals, z-scored ordinals) and exported as per-byte
lookup tables for both linear weights and latent vectors, so inference stays O(d*C*K) ~ 200 FLOPs/item.
We expect dev accuracy >0.855 (beating label-linear's 0.8524) at similar cost (~800 Ir/item). If accuracy
does not exceed label-linear, the interactions are not helpful for this task.
```
```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (will be tuned on the last 20% of train.in)
K_CHOICES = [4, 8, 16]
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 30
SAMPLES_PER_EPOCH = 600000  # same as label-linear


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_features(card, X):
    """Return (Z, feature_info) where Z is n x M dense float32 matrix,
       feature_info is list of (type, col, params) for each feature index."""
    types = card["input"]["types"]
    d = card["input"]["bytes"]
    ordinal_cols = []
    categorical_cols = []
    for j, t in enumerate(types):
        if t == "ordinal":
            ordinal_cols.append(j)
        else:
            categorical_cols.append(j)

    # Compute ordinal stats and categorical vocabularies on the given X
    ordinal_stats = {}
    for j in ordinal_cols:
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std()
        if sd == 0:
            sd = 1.0
        ordinal_stats[j] = (mu, sd)

    cat_vocabs = {}
    cat_val_to_idx = {}
    for j in categorical_cols:
        vals = np.unique(X[:, j])
        cat_vocabs[j] = vals
        mapping = {v: i for i, v in enumerate(vals)}
        # unseen (255) gets index len(vals)
        mapping[255] = len(vals)
        cat_val_to_idx[j] = mapping

    # Assign feature indices
    feature_info = []
    ordinal_feature_idx = {}
    cat_feature_start = {}
    idx = 0
    for j in range(d):
        if j in ordinal_cols:
            mu, sd = ordinal_stats[j]
            feature_info.append(("ordinal", j, mu, sd))
            ordinal_feature_idx[j] = idx
            idx += 1
        else:
            vals = cat_vocabs[j]
            cat_feature_start[j] = idx
            for v in vals:
                feature_info.append(("categorical", j, v))
                idx += 1
            # unseen slot
            feature_info.append(("categorical", j, 255))
            idx += 1

    M = idx
    n = X.shape[0]
    Z = np.zeros((n, M), dtype=np.float32)

    for i in range(n):
        for j in ordinal_cols:
            f_idx = ordinal_feature_idx[j]
            mu, sd = ordinal_stats[j]
            Z[i, f_idx] = (X[i, j] - mu) / sd
        for j in categorical_cols:
            b = X[i, j]
            mapping = cat_val_to_idx[j]
            f_idx = cat_feature_start[j] + mapping.get(b, mapping[255])
            Z[i, f_idx] = 1.0

    return Z, feature_info, ordinal_stats, cat_val_to_idx, cat_feature_start


def train_fm(Z, y, C, K, lr, l2, batch, epochs, rng):
    n, M = Z.shape
    # Parameters
    W = np.zeros((M, C), dtype=np.float32)
    V = np.zeros((M, C, K), dtype=np.float32)
    # Xavier init for V
    V = (rng.uniform(-1, 1, (M, C, K)) * math.sqrt(6.0 / M)).astype(np.float32)

    # Adam state
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    Z_sq = Z * Z  # precompute for interaction gradient

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z = Z[idx]          # B x M
            z_sq = Z_sq[idx]    # B x M
            yy = y[idx]         # B

            B = len(idx)
            # Forward
            linear = z @ W                      # B x C
            S = np.einsum('bm,mck->bck', z, V)  # B x C x K
            S_sq = S * S
            V_sq = V * V                        # M x C x K
            ZV_sq = z_sq @ V_sq                 # B x C x K
            interaction = 0.5 * np.sum(S_sq - ZV_sq, axis=2)  # B x C
            logits = linear + interaction       # B x C

            # Softmax
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # Gradient wrt logits
            grad_logits = probs.copy()
            grad_logits[np.arange(B), yy] -= 1.0
            grad_logits /= B  # B x C

            # Gradient wrt W
            grad_W = z.T @ grad_logits  # M x C

            # Gradient wrt V
            grad_V = np.zeros_like(V)
            for c in range(C):
                g = grad_logits[:, c]  # B
                S_c = S[:, c, :]       # B x K
                # term1: Z.T @ (g * S_c)  -> M x K
                term1 = z.T @ (g[:, None] * S_c)
                # term2: (Z_sq.T @ g) * V[:, c, :] -> M x K
                term2 = (z_sq.T @ g)[:, None] * V[:, c, :]
                grad_V[:, c, :] = term1 - term2

            # L2 regularization
            grad_W += l2 * W
            grad_V += l2 * V

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            m_W = beta1 * m_W + (1 - beta1) * grad_W
            v_W = beta2 * v_W + (1 - beta2) * (grad_W * grad_W)
            m_W_hat = m_W / (1 - beta1 ** t)
            v_W_hat = v_W / (1 - beta2 ** t)
            W -= lr * m_W_hat / (np.sqrt(v_W_hat) + eps)

            m_V = beta1 * m_V + (1 - beta1) * grad_V
            v_V = beta2 * v_V + (1 - beta2) * (grad_V * grad_V)
            m_V_hat = m_V / (1 - beta1 ** t)
            v_V_hat = v_V / (1 - beta2 ** t)
            V -= lr * m_V_hat / (np.sqrt(v_V_hat) + eps)

    return W, V


def evaluate(Z, y, W, V, C):
    n = Z.shape[0]
    linear = Z @ W
    S = np.einsum('nm,nck->nck', Z, V)  # wait, V is M x C x K, Z is n x M
    # Actually S = Z @ V for each class and k: (n x M) @ (M x C x K) -> n x C x K
    S = np.einsum('nm,mck->nck', Z, V)
    V_sq = V * V
    Z_sq = Z * Z
    ZV_sq = np.einsum('nm,mck->nck', Z_sq, V_sq)
    interaction = 0.5 * np.sum(S * S - ZV_sq, axis=2)
    logits = linear + interaction
    logits -= logits.max(axis=1, keepdims=True)
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    pred = probs.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]

    rng = np.random.default_rng(SEED)

    # Split for tuning: last 20% in file order
    n = X.shape[0]
    split = int(0.8 * n)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    # Build features on training portion only (for tuning)
    Z_train, feat_info, ord_stats, cat_map, cat_start = build_features(card, X_train)
    Z_val, _, _, _, _ = build_features(card, X_val)  # uses same stats/vocabs from train

    best_K = 8
    best_acc = -1.0
    best_W, best_V = None, None

    for K in K_CHOICES:
        W, V = train_fm(Z_train, y_train, C, K, LR, L2, BATCH, EPOCHS, rng)
        acc = evaluate(Z_val, y_val, W, V, C)
        if acc > best_acc:
            best_acc = acc
            best_K = K
            best_W, best_V = W, V

    # Retrain on all data with best_K
    Z_all, feat_info, ord_stats, cat_map, cat_start = build_features(card, X)
    best_W, best_V = train_fm(Z_all, y, C, best_K, LR, L2, BATCH, EPOCHS, rng)

    # Export weights.bin: magic, d, K, C; then per column 256 * C * (1+K) floats
    # Order: for each column j, for each byte b in 0..255, for each class c:
    #   linear_weight, then K latent weights
    M = best_W.shape[0]
    magic = 0x464D3231  # "FM21"
    out = struct.pack("<4i", magic, d, best_K, C)

    # We need to map each (column, byte) to feature index and value (z-score for ordinal, 1 for cat)
    # Build lookup tables
    linear_table = np.zeros((d, 256, C), dtype=np.float32)
    latent_table = np.zeros((d, 256, C, best_K), dtype=np.float32)

    types = card["input"]["types"]
    for j in range(d):
        if types[j] == "ordinal":
            mu, sd = ord_stats[j]
            f_idx = feat_info.index(("ordinal", j, mu, sd))  # slow but d=14, fine
            w = best_W[f_idx]  # C
            v = best_V[f_idx]  # C x K
            for b in range(256):
                z = (b - mu) / sd
                linear_table[j, b] = z * w
                latent_table[j, b] = z * v
        else:
            mapping = cat_map[j]
            start = cat_start[j]
            for b in range(256):
                cat_idx = mapping.get(b, mapping[255])
                f_idx = start + cat_idx
                linear_table[j, b] = best_W[f_idx]
                latent_table[j, b] = best_V[f_idx]

    # Write tables
    out += linear_table.astype("<f4").tobytes()
    out += latent_table.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine (degree 2) for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: one byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + (long)d * 256 * C * (1L + K) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *lin = (const float *)(hd + 4);                 // d * 256 * C
    const float *lat = lin + (long)d * 256 * C;                 // d * 256 * C * K

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit[256];  // C <= 256
        float sum_v[256][64];   // C x K, K<=64
        float sum_v2[256][64];
        for (int c = 0; c < C; c++) {
            logit[c] = 0.0f;
            for (int u = 0; u < K; u++) {
                sum_v[c][u] = 0.0f;
                sum_v2[c][u] = 0.0f;
            }
        }

        for (int j = 0; j < d; j++) {
            unsigned char b = xi[j];
            const float *lin_ptr = lin + ((long)j * 256 + b) * C;
            const float *lat_ptr = lat + ((long)j * 256 + b) * C * K;
            for (int c = 0; c < C; c++) {
                logit[c] += lin_ptr[c];
                for (int u = 0; u < K; u++) {
                    float v = lat_ptr[(long)c * K + u];
                    sum_v[c][u] += v;
                    sum_v2[c][u] += v * v;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int u = 0; u < K; u++) {
                inter += sum_v[c][u] * sum_v[c][u] - sum_v2[c][u];
            }
            logit[c] += 0.5f * inter;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logit[c] > logit[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```