```hypothesis
Family: label-fm (factorization machine with latent dim K=8).  
Why: Adult benefits from pairwise interactions (e.g., education × occupation). FM captures these with O(K·d) parameters and the efficient (∑vx)²−∑v²x² trick, so inference stays fast. Same per-byte lookup tables as label-linear avoid one-hot expansion at runtime.  
Success: dev accuracy > 0.86 (beats label-linear 0.8524) with Ir/item < 3000 (below label-mlp16 2325). Failure: accuracy ≤ label-linear or cost ≥ label-mlp16.
```

```python
"""Factorization Machine for tabular label tasks (fixed-size byte items).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encoding: ordinal -> z-scored, categorical -> one-hot over training values.
Model: w0 + Σ w_i x_i + ½ Σ_f [(Σ V_{i,f} x_i)² - Σ V_{i,f}² x_i²].
Exported as per-byte lookup tables: int32 magic 0x464D4631, d, K, C; float32 w0;
float32 lin[d][256]; float32 lat[d][256][K]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100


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
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)

    # Preprocessing: compute expanded dimension mapping and build Z
    expansions = []  # list of (feature_idx, category_idx) for each expanded dim
    ordinal_params = []  # (mu, sigma) per ordinal feature
    cat_maps = []  # per categorical feature: dict byte->expanded_idx
    for j, t in enumerate(types):
        if t == "ordinal":
            col = X[:, j].astype(np.float64)
            mu, sigma = col.mean(), col.std() or 1.0
            ordinal_params.append((mu, sigma))
            expansions.append((j, -1))  # -1 marks ordinal
        else:
            vals = np.unique(X[:, j])
            mapping = {v: i for i, v in enumerate(vals)}
            cat_maps.append(mapping)
            for v in vals:
                expansions.append((j, mapping[v]))
            # unseen (255) will map to no expanded dimension -> zero contribution

    D = len(expansions)
    n = X.shape[0]
    Z = np.zeros((n, D), dtype=np.float32)
    exp_idx = 0
    for j, t in enumerate(types):
        if t == "ordinal":
            mu, sigma = ordinal_params[j]
            Z[:, exp_idx] = (X[:, j] - mu) / sigma
            exp_idx += 1
        else:
            mapping = cat_maps[j]
            for v, idx in mapping.items():
                Z[X[:, j] == v, exp_idx] = 1.0
                exp_idx += 1

    # Model parameters
    w0 = np.float32(0.0)
    w = np.zeros(D, dtype=np.float32)
    V = (rng.normal(0, 0.01, (D, K))).astype(np.float32)

    # Adam state
    params = [w0, w, V]
    # We'll keep separate state for each parameter array
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]          # (b, D)
            yy = y[idx]         # (b,)

            # Forward
            s_f = z @ V                    # (b, K)
            s_sq = (z * z) @ (V * V)       # (b, K)
            interaction = 0.5 * np.sum(s_f * s_f - s_sq, axis=1)  # (b,)
            logit = w0 + z @ w + interaction
            p = 1.0 / (1.0 + np.exp(-logit))
            grad_logit = (p - yy).astype(np.float32)  # (b,)

            # Gradients
            g_w0 = np.sum(grad_logit)
            g_w = z.T @ grad_logit
            # g_V = z.T @ (grad_logit[:, None] * s_f) - (z*z).T @ (grad_logit[:, None] * V)
            g_V = z.T @ (grad_logit[:, None] * s_f) - (z * z).T @ (grad_logit[:, None] * V)

            # L2 regularization
            g_w += L2 * w
            g_V += L2 * V

            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            # Update w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + eps)

            # Update w
            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + eps)

            # Update V
            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            m_V_hat = m_V / (1 - beta1 ** t)
            v_V_hat = v_V / (1 - beta2 ** t)
            V -= LR * m_V_hat / (np.sqrt(v_V_hat) + eps)

    # Build lookup tables
    # lin_table[d][256], lat_table[d][256][K]
    lin_table = np.zeros((d, 256), dtype=np.float32)
    lat_table = np.zeros((d, 256, K), dtype=np.float32)

    exp_idx = 0
    for j, t in enumerate(types):
        if t == "ordinal":
            mu, sigma = ordinal_params[j]
            for v in range(256):
                z = (v - mu) / sigma
                lin_table[j, v] = w[exp_idx] * z
                lat_table[j, v, :] = V[exp_idx, :] * z
            exp_idx += 1
        else:
            mapping = cat_maps[j]
            for v in range(256):
                if v in mapping:
                    dim = exp_idx + mapping[v]
                    lin_table[j, v] = w[dim]
                    lat_table[j, v, :] = V[dim, :]
                else:
                    lin_table[j, v] = 0.0
                    lat_table[j, v, :] = 0.0
            exp_idx += len(mapping)

    # Write weights.bin
    magic = 0x464D4631  # 'FMF1'
    header = struct.pack("<4i", magic, d, K, C)
    out = header + struct.pack("<f", w0) + lin_table.astype("<f4").tobytes() + lat_table.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D4631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || K <= 0 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * d * 256 * (1 + K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *lin = p + 1;
    const float *lat = lin + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_lat = (float *)malloc(K * sizeof(float));
    float *sum_sq_lat = (float *)malloc(K * sizeof(float));
    if (!sum_lat || !sum_sq_lat) { fprintf(stderr, "malloc failed\n"); exit(3); }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float score = w0;
        for (int f = 0; f < K; f++) { sum_lat[f] = 0.0f; sum_sq_lat[f] = 0.0f; }
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            long idx = (long)j * 256 + v;
            score += lin[idx];
            const float *lat_ptr = lat + idx * K;
            for (int f = 0; f < K; f++) {
                float val = lat_ptr[f];
                sum_lat[f] += val;
                sum_sq_lat[f] += val * val;
            }
        }
        for (int f = 0; f < K; f++) {
            score += 0.5f * (sum_lat[f] * sum_lat[f] - sum_sq_lat[f]);
        }
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```