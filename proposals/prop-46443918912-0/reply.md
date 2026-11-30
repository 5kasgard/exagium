```hypothesis
Family: label-fm (Factorization Machine with mixed ordinal/categorical embeddings).
Why: Adult income has strong feature interactions (e.g., education×occupation, marital×sex). FM captures pairwise interactions via low-rank embeddings (k=8) with O(d·k) inference, cheaper than GBDT/MLP. Ordinal features use a single embedding scaled by normalized bin; categorical use per-value embeddings. The FM trick computes interactions in O(k) via (sum v)^2 - sum v^2.
Failure: If dev accuracy ≤ 0.8524 (label-linear) or Ir/item > 1000 (label-linear is 719).
```

```python
"""Factorization Machine for tabular label tasks: ordinal (z-scored) + categorical (256-way embeddings).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
K = 8
LR = 0.01
L2 = 1e-4
BATCH = 256
EPOCHS = 50
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8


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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # 0/1
    d = X.shape[1]
    types = card["input"]["types"]
    ord_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]

    # Normalization for ordinal (on full train)
    ord_mean = X[:, ord_idx].mean(axis=0).astype(np.float32)
    ord_std = X[:, ord_idx].std(axis=0).astype(np.float32)
    ord_std[ord_std == 0] = 1.0

    rng = np.random.default_rng(SEED)
    # Parameters
    bias = np.float32(0.0)
    # Linear weights: ordinal -> scalar per feature, categorical -> 256 per feature
    w_ord = np.zeros(len(ord_idx), np.float32)
    w_cat = [np.zeros(256, np.float32) for _ in cat_idx]
    # Embeddings: ordinal -> k per feature, categorical -> 256 x k per feature
    v_ord = (rng.normal(0, 0.01, (len(ord_idx), K))).astype(np.float32)
    v_cat = [(rng.normal(0, 0.01, (256, K))).astype(np.float32) for _ in cat_idx]

    # Adam state
    def zeros_like_list(lst):
        return [np.zeros_like(x) for x in lst]

    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_w_ord, v_w_ord = np.zeros_like(w_ord), np.zeros_like(w_ord)
    m_w_cat, v_w_cat = zeros_like_list(w_cat), zeros_like_list(w_cat)
    m_v_ord, v_v_ord = np.zeros_like(v_ord), np.zeros_like(v_ord)
    m_v_cat, v_v_cat = zeros_like_list(v_cat), zeros_like_list(v_cat)

    n = X.shape[0]
    steps = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            bsz = len(idx)

            # Forward
            # Ordinal part
            x_ord = (xb[:, ord_idx].astype(np.float32) - ord_mean) / ord_std  # (bsz, n_ord)
            # Categorical part: indices
            x_cat = xb[:, cat_idx]  # (bsz, n_cat)

            # Linear term
            linear = bias + x_ord @ w_ord
            for c_i, c in enumerate(cat_idx):
                linear += w_cat[c_i][x_cat[:, c]]

            # Embeddings scaled
            # v_scaled_ord: (bsz, n_ord, K)
            v_scaled_ord = x_ord[:, :, None] * v_ord[None, :, :]
            # v_scaled_cat: list of (bsz, K)
            v_scaled_cat = [v_cat[c_i][x_cat[:, c]] for c_i, c in enumerate(cat_idx)]

            # FM interaction via sum_v^2 - sum_v2
            sum_v = v_scaled_ord.sum(axis=1)  # (bsz, K)
            for vc in v_scaled_cat:
                sum_v += vc
            sum_v2 = (v_scaled_ord ** 2).sum(axis=1)
            for vc in v_scaled_cat:
                sum_v2 += vc ** 2
            inter = 0.5 * ((sum_v ** 2 - sum_v2).sum(axis=1))

            logit = linear + inter
            sig = 1.0 / (1.0 + np.exp(-logit))
            g = (sig - yb).astype(np.float32)  # (bsz,)

            # Backward
            # bias
            db = g.mean()
            # linear weights
            dw_ord = (x_ord * g[:, None]).mean(axis=0)
            dw_cat = []
            for c_i, c in enumerate(cat_idx):
                dw = np.zeros(256, np.float32)
                np.add.at(dw, x_cat[:, c], g)
                dw /= bsz
                dw_cat.append(dw)

            # interaction gradients
            # d_inter/d_v_scaled_j = sum_v - v_scaled_j
            # For ordinal: dv_ord = mean over batch of g[:,None] * (sum_v - v_scaled_ord) * x_ord[:,:,None]
            grad_sum_v = g[:, None] * (sum_v - v_scaled_ord)  # (bsz, n_ord, K)
            dv_ord = (grad_sum_v * x_ord[:, :, None]).mean(axis=0)
            # For categorical:
            dv_cat = []
            for c_i, c in enumerate(cat_idx):
                vc = v_scaled_cat[c_i]
                gsv = g[:, None] * (sum_v - vc)  # (bsz, K)
                dv = np.zeros((256, K), np.float32)
                np.add.at(dv, x_cat[:, c], gsv)
                dv /= bsz
                dv_cat.append(dv)

            # L2 regularization
            dw_ord += L2 * w_ord
            for c_i in range(len(cat_idx)):
                dw_cat[c_i] += L2 * w_cat[c_i]
            dv_ord += L2 * v_ord
            for c_i in range(len(cat_idx)):
                dv_cat[c_i] += L2 * v_cat[c_i]

            # Adam update
            steps += 1
            # bias
            m_bias = BETA1 * m_bias + (1 - BETA1) * db
            v_bias = BETA2 * v_bias + (1 - BETA2) * db * db
            m_hat = m_bias / (1 - BETA1 ** steps)
            v_hat = v_bias / (1 - BETA2 ** steps)
            bias -= LR * m_hat / (np.sqrt(v_hat) + EPS)

            # w_ord
            m_w_ord = BETA1 * m_w_ord + (1 - BETA1) * dw_ord
            v_w_ord = BETA2 * v_w_ord + (1 - BETA2) * dw_ord * dw_ord
            w_ord -= LR * (m_w_ord / (1 - BETA1 ** steps)) / (np.sqrt(v_w_ord / (1 - BETA2 ** steps)) + EPS)

            # v_ord
            m_v_ord = BETA1 * m_v_ord + (1 - BETA1) * dv_ord
            v_v_ord = BETA2 * v_v_ord + (1 - BETA2) * dv_ord * dv_ord
            v_ord -= LR * (m_v_ord / (1 - BETA1 ** steps)) / (np.sqrt(v_v_ord / (1 - BETA2 ** steps)) + EPS)

            # categorical
            for c_i in range(len(cat_idx)):
                # w_cat
                m_w_cat[c_i] = BETA1 * m_w_cat[c_i] + (1 - BETA1) * dw_cat[c_i]
                v_w_cat[c_i] = BETA2 * v_w_cat[c_i] + (1 - BETA2) * dw_cat[c_i] * dw_cat[c_i]
                w_cat[c_i] -= LR * (m_w_cat[c_i] / (1 - BETA1 ** steps)) / (np.sqrt(v_w_cat[c_i] / (1 - BETA2 ** steps)) + EPS)
                # v_cat
                m_v_cat[c_i] = BETA1 * m_v_cat[c_i] + (1 - BETA1) * dv_cat[c_i]
                v_v_cat[c_i] = BETA2 * v_v_cat[c_i] + (1 - BETA2) * dv_cat[c_i] * dv_cat[c_i]
                v_cat[c_i] -= LR * (m_v_cat[c_i] / (1 - BETA1 ** steps)) / (np.sqrt(v_v_cat[c_i] / (1 - BETA2 ** steps)) + EPS)

    # Pack weights.bin
    # Magic: 0x464D4C31 ("FML1")
    # d, K, C, n_ord, n_cat
    # For each feature in original order: type (0 ord, 1 cat)
    # bias
    # For each feature:
    #   if ord: mean, std, w, v[K]
    #   if cat: w[256], v[256*K]
    out = bytearray()
    out += struct.pack("<I", 0x464D4C31)
    out += struct.pack("<5i", d, K, 2, len(ord_idx), len(cat_idx))
    # feature types
    for t in types:
        out += struct.pack("<B", 0 if t == "ordinal" else 1)
    out += struct.pack("<f", bias)
    ord_ptr = 0
    cat_ptr = 0
    for t in types:
        if t == "ordinal":
            out += struct.pack("<ff", ord_mean[ord_ptr], ord_std[ord_ptr])
            out += struct.pack("<f", w_ord[ord_ptr])
            out += v_ord[ord_ptr].astype("<f4").tobytes()
            ord_ptr += 1
        else:
            out += w_cat[cat_ptr].astype("<f4").tobytes()
            out += v_cat[cat_ptr].astype("<f4").tobytes()
            cat_ptr += 1
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class (0/1). */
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
    if (nw < 4) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x464D4C31) { fprintf(stderr, "bad magic\n"); return 3; }
    const unsigned char *p = wb + 4;
    auto read_i32 = [&](int32_t *out) {
        *out = (int32_t)(p[0] | p[1] << 8 | p[2] << 16 | p[3] << 24); p += 4;
    };
    auto read_f32 = [&](float *out) {
        uint32_t u = p[0] | p[1] << 8 | p[2] << 16 | p[3] << 24;
        *out = *(float*)&u; p += 4;
    };
    int d, K, C, n_ord, n_cat;
    read_i32(&d); read_i32(&K); read_i32(&C); read_i32(&n_ord); read_i32(&n_cat);
    if (C != 2 || d != 14 || nw < (long)(p - wb)) { fprintf(stderr, "bad header\n"); return 3; }
    unsigned char *types = malloc(d);
    memcpy(types, p, d); p += d;
    float bias; read_f32(&bias);

    // Allocate parameter arrays in original feature order
    float *ord_mean = malloc(n_ord * sizeof(float));
    float *ord_std  = malloc(n_ord * sizeof(float));
    float *ord_w    = malloc(n_ord * sizeof(float));
    float *ord_v    = malloc((long)n_ord * K * sizeof(float));
    float **cat_w   = malloc(n_cat * sizeof(float*));
    float **cat_v   = malloc(n_cat * sizeof(float*));
    int oi = 0, ci = 0;
    for (int j = 0; j < d; j++) {
        if (types[j] == 0) {
            read_f32(&ord_mean[oi]); read_f32(&ord_std[oi]);
            read_f32(&ord_w[oi]);
            memcpy(&ord_v[(long)oi * K], p, K * sizeof(float)); p += K * sizeof(float);
            oi++;
        } else {
            cat_w[ci] = malloc(256 * sizeof(float));
            memcpy(cat_w[ci], p, 256 * sizeof(float)); p += 256 * sizeof(float);
            cat_v[ci] = malloc(256L * K * sizeof(float));
            memcpy(cat_v[ci], p, 256L * K * sizeof(float)); p += 256L * K * sizeof(float);
            ci++;
        }
    }
    if (p != wb + nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }
    free(wb);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(K * sizeof(float));
    float *sum_v2 = malloc(K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = bias;
        oi = 0; ci = 0;
        // Clear accumulators
        for (int kk = 0; kk < K; kk++) { sum_v[kk] = 0.0f; sum_v2[kk] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            if (types[j] == 0) {
                float xn = (val - ord_mean[oi]) / ord_std[oi];
                linear += ord_w[oi] * xn;
                const float *v = &ord_v[(long)oi * K];
                for (int kk = 0; kk < K; kk++) {
                    float sv = v[kk] * xn;
                    sum_v[kk] += sv;
                    sum_v2[kk] += sv * sv;
                }
                oi++;
            } else {
                linear += cat_w[ci][val];
                const float *v = &cat_v[ci][(long)val * K];
                for (int kk = 0; kk < K; kk++) {
                    float sv = v[kk];
                    sum_v[kk] += sv;
                    sum_v2[kk] += sv * sv;
                }
                ci++;
            }
        }
        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            float diff = sum_v[kk] * sum_v[kk] - sum_v2[kk];
            inter += 0.5f * diff;
        }
        float logit = linear + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```