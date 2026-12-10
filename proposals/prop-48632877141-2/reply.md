```hypothesis
Propose a degree-2 Factorization Machine (FM) with 8-dimensional embeddings (family "label-fm"). FMs capture pairwise feature interactions via low-rank embeddings, which suits tabular data with mixed ordinal/categorical features. It should surpass label-linear (0.8524) by modeling interactions, while staying faster than label-gbdt (7570 Ir/item). Failure: dev accuracy ≤ 0.8524 or inference cost ≥ 2× label-linear.
```

```python
"""Factorization Machine (degree 2) for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy.
Encoding: ordinal -> z-scored, categorical -> one-hot over training values.
FM: logit = w0 + Σ w_i z_i + ½( (Σ V_i z_i)² - Σ (V_i²) z_i² )
Exported as per-byte lookup tables: int32 magic 0x464D0001, d, K, k_fm, C;
float32 w0; for each original feature: linear[256], emb[256][k_fm], sq[256]."""
import json, math, struct, sys

import numpy as np

K_FM = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Build expanded feature matrix Z and mapping from original feature to expanded columns
    enc_linear = []   # for each original feature: (type, params)
    expanded_cols = []  # list of lists: expanded column indices for each original feature
    Z_parts = []
    col_idx = 0
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            z = ((v - mu) / sd).astype(np.float32)
            Z_parts.append(z[:, None])
            expanded_cols.append([col_idx])
            col_idx += 1
            enc_linear.append(("ordinal", (mu, sd)))
        else:
            vals = np.unique(X[:, j])
            mapping = {val: i for i, val in enumerate(vals)}
            L = len(vals)
            Z_cat = np.zeros((X.shape[0], L), dtype=np.float32)
            for i, val in enumerate(X[:, j]):
                if val in mapping:
                    Z_cat[i, mapping[val]] = 1.0
            Z_parts.append(Z_cat)
            expanded_cols.append(list(range(col_idx, col_idx + L)))
            col_idx += L
            enc_linear.append(("categorical", (vals, mapping)))

    Z = np.concatenate(Z_parts, axis=1).astype(np.float32)
    n, K = Z.shape

    # FM parameters
    w0 = 0.0
    w = np.zeros(K, dtype=np.float32)
    V = (rng.normal(0, 0.01, (K, K_FM))).astype(np.float32)

    params = [w0, w, V]
    # Adam state: for w0 (scalar), w (K), V (K, K_FM)
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            b = len(yy)

            # Forward
            linear = w0 + z @ w
            ZV = z @ V
            Z2 = z * z
            V2 = V * V
            sum_ZV_sq = np.sum(ZV * ZV, axis=1)
            sum_Z2V2 = Z2 @ V2
            inter = 0.5 * (sum_ZV_sq - sum_Z2V2)
            logit = linear + inter

            # Logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-logit))
            d_logit = (p - yy) / b  # (b,)

            # Gradients
            grad_w0 = np.sum(d_logit)
            grad_w = z.T @ d_logit + L2 * w
            # grad_V = z.T @ (d_logit[:, None] * ZV) - (Z2).T @ (d_logit[:, None] * V) + L2 * V
            grad_V = (z.T @ (d_logit[:, None] * ZV)) - (Z2.T @ (d_logit[:, None] * V)) + L2 * V

            t += 1
            # Adam updates
            # w0
            m_w0 = 0.9 * m_w0 + 0.1 * grad_w0
            v_w0 = 0.999 * v_w0 + 0.001 * grad_w0 * grad_w0
            w0 -= LR * (m_w0 / (1 - 0.9 ** t)) / (math.sqrt(v_w0 / (1 - 0.999 ** t)) + 1e-8)
            # w
            m_w = 0.9 * m_w + 0.1 * grad_w
            v_w = 0.999 * v_w + 0.001 * grad_w * grad_w
            w -= LR * (m_w / (1 - 0.9 ** t)) / (np.sqrt(v_w / (1 - 0.999 ** t)) + 1e-8)
            # V
            m_V = 0.9 * m_V + 0.1 * grad_V
            v_V = 0.999 * v_V + 0.001 * grad_V * grad_V
            V -= LR * (m_V / (1 - 0.9 ** t)) / (np.sqrt(v_V / (1 - 0.999 ** t)) + 1e-8)

    # Build per-byte lookup tables for inference
    linear_tables = np.zeros((d, 256), dtype=np.float32)
    emb_tables = np.zeros((d, 256, K_FM), dtype=np.float32)
    sq_tables = np.zeros((d, 256), dtype=np.float32)

    for j in range(d):
        cols = expanded_cols[j]
        typ, params = enc_linear[j]
        if typ == "ordinal":
            mu, sd = params
            col = cols[0]
            w_col = w[col]
            V_col = V[col]
            V_col_sq = np.sum(V_col * V_col)
            for v in range(256):
                z = (v - mu) / sd
                linear_tables[j, v] = w_col * z
                emb_tables[j, v] = V_col * z
                sq_tables[j, v] = V_col_sq * z * z
        else:
            vals, mapping = params
            for v in range(256):
                if v in mapping:
                    col = cols[mapping[v]]
                    linear_tables[j, v] = w[col]
                    emb_tables[j, v] = V[col]
                    sq_tables[j, v] = np.sum(V[col] * V[col])
                else:
                    linear_tables[j, v] = 0.0
                    emb_tables[j, v] = 0.0
                    sq_tables[j, v] = 0.0

    # Write weights.bin
    magic = 0x464D0001
    header = struct.pack("<5i", magic, d, K, K_FM, C)
    out = bytearray()
    out += header
    out += struct.pack("<f", w0)
    for j in range(d):
        out += linear_tables[j].astype("<f4").tobytes()
        out += emb_tables[j].astype("<f4").tobytes()
        out += sq_tables[j].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (degree 2) inference for label tasks.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (original features). Output: 1 byte class (0/1). */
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
    if (nw < 20) { fprintf(stderr, "bad weights (too small)\n"); return 3; }

    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D0001) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], k_fm = hd[3], C = hd[4];
    if (d != 14 || C != 2 || k_fm <= 0 || k_fm > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }

    size_t expected = 20 + 4 + (size_t)d * 256 * (2 + k_fm) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld, expected %zu\n", nw, expected); return 3; }

    float *ptr = (float *)(wb + 20);
    float w0 = *ptr++;
    float *linear_tables = ptr; ptr += d * 256;
    float *emb_tables = ptr; ptr += d * 256 * k_fm;
    float *sq_tables = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = calloc(k_fm, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear_sum = w0;
        float sq_sum = 0.0f;
        for (int f = 0; f < k_fm; f++) emb_sum[f] = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            linear_sum += linear_tables[j * 256 + v];
            sq_sum += sq_tables[j * 256 + v];
            const float *emb_row = emb_tables + (j * 256 + v) * k_fm;
            for (int f = 0; f < k_fm; f++) emb_sum[f] += emb_row[f];
        }

        float emb_dot = 0.0f;
        for (int f = 0; f < k_fm; f++) emb_dot += emb_sum[f] * emb_sum[f];
        float inter = 0.5f * (emb_dot - sq_sum);
        float logit = linear_sum + inter;

        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }

    free(wb);
    if (x) free(x);
    free(emb_sum);
    return 0;
}
```