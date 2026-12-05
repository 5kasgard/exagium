```hypothesis
We propose a Factorization Machine (FM) with latent dimension 4. FM captures pairwise feature interactions crucial for tabular data like Adult, while remaining lightweight. The model uses the same per-byte lookup table encoding as label-linear for fast inference. We expect it to beat label-linear accuracy (0.8524) with similar or slightly higher cost. If dev accuracy does not exceed 0.855, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Encodes ordinal as z-scored, categorical as one-hot over training values.
Learns w0, linear weights w, and latent vectors V (dim k=4) via SGD with momentum.
Exports as per-byte lookup tables: int32 magic 0x464D2020, d, k; float32 w0;
then for each of d columns: 256 * (1 + k + 1) floats (lin, lat[k], sqnorm)."""
import json, math, struct, sys

import numpy as np

SEED = 1
K = 4
LR = 0.1
MOMENTUM = 0.9
L2 = 1e-4
BATCH = 256
EPOCHS = 20

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    types = card["input"]["types"]
    C = card["classes"]

    # Build feature mapping
    feat_info = []  # list of (col_type, params)
    # For ordinal: (mean, std)
    # For categorical: dict value->feature_index
    feature_of_col = []  # for each column, list of feature indices
    feature_col = []     # feature index -> column index
    feature_val = []     # for ordinal: (mean, std); for categorical: value (not used directly)
    rng = np.random.default_rng(SEED)

    for j, t in enumerate(types):
        col_vals = X[:, j]
        if t == "ordinal":
            mu = col_vals.mean()
            sd = col_vals.std()
            if sd == 0:
                sd = 1.0
            feat_idx = len(feature_col)
            feature_of_col.append([feat_idx])
            feature_col.append(j)
            feature_val.append(('ordinal', mu, sd))
        else:
            uniq = np.unique(col_vals)
            uniq = uniq[uniq != 255]  # exclude unseen marker
            indices = list(range(len(feature_col), len(feature_col) + len(uniq)))
            feature_of_col.append(indices)
            for v in uniq:
                feature_col.append(j)
                feature_val.append(('categorical', v))
    n_feats = len(feature_col)

    # Initialize parameters
    w0 = 0.0
    w = np.zeros(n_feats, dtype=np.float32)
    V = (rng.normal(0, 0.01, (n_feats, K))).astype(np.float32)

    # Momentum buffers
    v_w0 = 0.0
    v_w = np.zeros_like(w)
    v_V = np.zeros_like(V)

    # Helper to compute feature vector for a batch
    def get_batch_features(idx):
        # returns (lin_part, lat_part, sq_part) for each example? Actually we need to compute per example.
        # We'll compute the feature values for each example in the batch.
        batch_size = len(idx)
        # For each example, we need the active features and their values.
        # Since each column contributes exactly one feature (or none for unseen categorical),
        # we can compute the linear, latent, and sqnorm contributions per column per example.
        # But we have the parameters per feature. Let's compute per example by iterating columns.
        # We'll do vectorized per column.
        lin = np.zeros(batch_size, dtype=np.float32)
        lat = np.zeros((batch_size, K), dtype=np.float32)
        sq = np.zeros(batch_size, dtype=np.float32)
        for j in range(d):
            col_feat_indices = feature_of_col[j]
            if not col_feat_indices:
                continue
            col_type = types[j]
            vals = X[idx, j]
            if col_type == "ordinal":
                feat_idx = col_feat_indices[0]
                _, mu, sd = feature_val[feat_idx]
                x = (vals.astype(np.float32) - mu) / sd
                lin += w[feat_idx] * x
                lat += V[feat_idx] * x[:, None]
                sq += np.sum(V[feat_idx] ** 2) * (x ** 2)
            else:
                # categorical: one-hot
                for feat_idx in col_feat_indices:
                    _, cat_val = feature_val[feat_idx]
                    mask = (vals == cat_val)
                    if np.any(mask):
                        lin[mask] += w[feat_idx]
                        lat[mask] += V[feat_idx]
                        sq[mask] += np.sum(V[feat_idx] ** 2)
        return lin, lat, sq

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -20, 20)))

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for start in range(0, n, BATCH):
            batch_idx = order[start:start + BATCH]
            if len(batch_idx) == 0:
                continue
            y_batch = y[batch_idx]
            lin, lat, sq = get_batch_features(batch_idx)
            # FM score
            pairwise = 0.5 * (np.sum(lat * lat, axis=1) - sq)
            scores = w0 + lin + pairwise
            preds = sigmoid(scores)
            # Gradient of binary cross-entropy: pred - y
            grad = (preds - y_batch).astype(np.float32)
            # Gradients
            g_w0 = grad.mean()
            # For linear part: each feature's gradient is grad * x_i
            # For latent part: gradient for V_i is grad * (x_i * sum_lat - x_i^2 * V_i)
            # We'll accumulate per feature.
            g_w = np.zeros_like(w)
            g_V = np.zeros_like(V)
            # We need to compute per feature. Since each column has at most one active feature per example,
            # we can loop over columns again.
            for j in range(d):
                col_feat_indices = feature_of_col[j]
                if not col_feat_indices:
                    continue
                col_type = types[j]
                vals = X[batch_idx, j]
                if col_type == "ordinal":
                    feat_idx = col_feat_indices[0]
                    _, mu, sd = feature_val[feat_idx]
                    x = (vals.astype(np.float32) - mu) / sd
                    g_w[feat_idx] += np.dot(grad, x) / len(batch_idx)
                    # V gradient: for each example, grad * (x * sum_lat - x^2 * V_i)
                    # sum_lat is lat (batch_size, K)
                    g_V[feat_idx] += np.dot(grad * x, lat) / len(batch_idx) - np.dot(grad * x * x, V[feat_idx]) / len(batch_idx)
                else:
                    for feat_idx in col_feat_indices:
                        _, cat_val = feature_val[feat_idx]
                        mask = (vals == cat_val)
                        if np.any(mask):
                            g_w[feat_idx] += grad[mask].mean()
                            g_V[feat_idx] += np.dot(grad[mask], lat[mask]) / len(batch_idx) - np.dot(grad[mask], V[feat_idx]) / len(batch_idx)
            # Add L2 regularization
            g_w += L2 * w
            g_V += L2 * V

            # Momentum update
            v_w0 = MOMENTUM * v_w0 + LR * g_w0
            w0 -= v_w0
            v_w = MOMENTUM * v_w + LR * g_w
            w -= v_w
            v_V = MOMENTUM * v_V + LR * g_V
            V -= v_V

    # Build lookup tables for inference
    # For each column j (0..d-1) and each byte value v (0..255), compute:
    # lin_contrib, lat_contrib[K], sqnorm_contrib
    table_lin = np.zeros((d, 256), dtype=np.float32)
    table_lat = np.zeros((d, 256, K), dtype=np.float32)
    table_sq = np.zeros((d, 256), dtype=np.float32)

    for j in range(d):
        col_feat_indices = feature_of_col[j]
        if not col_feat_indices:
            continue
        col_type = types[j]
        if col_type == "ordinal":
            feat_idx = col_feat_indices[0]
            _, mu, sd = feature_val[feat_idx]
            for v in range(256):
                x = (v - mu) / sd
                table_lin[j, v] = w[feat_idx] * x
                table_lat[j, v] = V[feat_idx] * x
                table_sq[j, v] = np.sum(V[feat_idx] ** 2) * (x ** 2)
        else:
            # For unseen (255) and values not in training, contribution is zero (already initialized)
            for feat_idx in col_feat_indices:
                _, cat_val = feature_val[feat_idx]
                table_lin[j, cat_val] = w[feat_idx]
                table_lat[j, cat_val] = V[feat_idx]
                table_sq[j, cat_val] = np.sum(V[feat_idx] ** 2)

    # Write weights.bin
    magic = 0x464D2020  # "FM  "
    out = struct.pack("<3i", magic, d, K)
    out += struct.pack("<f", w0)
    # Flatten tables: for each column, 256 entries, each entry: lin (1), lat (K), sq (1)
    for j in range(d):
        for v in range(256):
            out += struct.pack("<f", table_lin[j, v])
            out += table_lat[j, v].astype("<f4").tobytes()
            out += struct.pack("<f", table_sq[j, v])
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for tabular label tasks.
 * ./infer weights.bin in.rec N
 * Each input record is d bytes (d from weights); output is one byte class index (0 or 1). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D2020) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2];
    if (d <= 0 || K <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    float *p = (float *)(hd + 4);
    float w0 = *p++;
    /* Expected size: 4 (w0) + d * 256 * (1 + K + 1) * 4 bytes */
    long expected = 16 + 4L + 4L * d * 256 * (K + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    /* Tables: for each column j, 256 entries, each: lin, lat[K], sq */
    float *table_lin = p;
    float *table_lat = p + d * 256;
    float *table_sq  = table_lat + d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float sum_lin = w0;
        float sum_lat[16];  /* K <= 16 in practice */
        float sum_sq = 0.0f;
        for (int u = 0; u < K; u++) sum_lat[u] = 0.0f;
        for (int j = 0; j < d; j++) {
            int idx = j * 256 + xi[j];
            sum_lin += table_lin[idx];
            const float *lat = table_lat + idx * K;
            for (int u = 0; u < K; u++) sum_lat[u] += lat[u];
            sum_sq += table_sq[idx];
        }
        float dot = 0.0f;
        for (int u = 0; u < K; u++) dot += sum_lat[u] * sum_lat[u];
        float pairwise = 0.5f * (dot - sum_sq);
        float score = sum_lin + pairwise;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```