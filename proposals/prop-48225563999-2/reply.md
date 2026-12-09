```hypothesis
Family: label-fm (factorization machine with shared interactions and class-specific linear terms).
Why: Adult data has mixed ordinal/categorical features; FM captures pairwise interactions efficiently with low-rank factors, improving over linear while staying cheaper than MLP/GBDT. Using class-specific linear terms but shared factors reduces parameters. Expect dev accuracy >0.855 with Ir/item ~1500 (between linear and mlp16). If dev accuracy <=0.8524 or Ir/item >2500, the model does not meet its goal.
```
```python
"""Factorization machine for tabular label tasks: shared k-factor interactions + per-class linear weights.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy+stdlib only.
Weights format: magic 0x464D4C31, d, k, C, types[d]; then per feature:
 ordinal: mu, sd, w[2], v[k]
 categorical: w[256][2], V[256][k]   (all float32 little-endian)"""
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
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Identify ordinal/categorical features
    ordinal_idx = [j for j, t in enumerate(types) if t == "ordinal"]
    cat_idx = [j for j, t in enumerate(types) if t == "categorical"]

    # Compute ordinal statistics
    mu = np.zeros(d, dtype=np.float32)
    sd = np.ones(d, dtype=np.float32)
    for j in ordinal_idx:
        v = X[:, j].astype(np.float32)
        mu[j] = v.mean()
        sd[j] = v.std() or 1.0

    # Initialize parameters (float32)
    bias = np.zeros(C, dtype=np.float32)
    # ordinal: w_ord[feat, class], v_ord[feat, k]
    w_ord = (rng.uniform(-0.01, 0.01, (d, C)) * np.array([1 if j in ordinal_idx else 0 for j in range(d)])[:, None]).astype(np.float32)
    v_ord = (rng.uniform(-0.01, 0.01, (d, K)) * np.array([1 if j in ordinal_idx else 0 for j in range(d)])[:, None]).astype(np.float32)
    # categorical: w_cat[feat, 256, class], V_cat[feat, 256, k]
    w_cat = np.zeros((d, 256, C), dtype=np.float32)
    V_cat = np.zeros((d, 256, K), dtype=np.float32)
    for j in cat_idx:
        w_cat[j] = rng.uniform(-0.01, 0.01, (256, C)).astype(np.float32)
        V_cat[j] = rng.uniform(-0.01, 0.01, (256, K)).astype(np.float32)

    # Adam state
    params = [bias, w_ord, v_ord, w_cat, V_cat]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            bsize = len(idx)

            # Forward
            scores = np.tile(bias, (bsize, 1))           # (b, C)
            sum_v = np.zeros((bsize, K), dtype=np.float32)
            sum_v2 = np.zeros((bsize, K), dtype=np.float32)

            # Ordinal features
            for j in ordinal_idx:
                val = (xb[:, j].astype(np.float32) - mu[j]) / sd[j]   # (b,)
                scores[:, 0] += w_ord[j, 0] * val
                scores[:, 1] += w_ord[j, 1] * val
                for u in range(K):
                    temp = val * v_ord[j, u]
                    sum_v[:, u] += temp
                    sum_v2[:, u] += temp * temp

            # Categorical features
            for j in cat_idx:
                cat = xb[:, j]   # (b,)
                scores[:, 0] += w_cat[j, cat, 0]
                scores[:, 1] += w_cat[j, cat, 1]
                for u in range(K):
                    temp = V_cat[j, cat, u]
                    sum_v[:, u] += temp
                    sum_v2[:, u] += temp * temp

            interaction = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)   # (b,)
            scores[:, 0] += interaction
            scores[:, 1] += interaction

            # Softmax loss gradient
            max_s = np.max(scores, axis=1, keepdims=True)
            exp_s = np.exp(scores - max_s)
            probs = exp_s / np.sum(exp_s, axis=1, keepdims=True)
            probs[np.arange(bsize), yb] -= 1.0
            grad_scores = probs / bsize   # (b, C)

            # Gradients
            g_bias = np.sum(grad_scores, axis=0).astype(np.float32)
            g_w_ord = np.zeros_like(w_ord)
            g_v_ord = np.zeros_like(v_ord)
            g_w_cat = np.zeros_like(w_cat)
            g_V_cat = np.zeros_like(V_cat)

            # Gradient of interaction term (shared)
            # dL/d_interaction = grad_scores[:,0] + grad_scores[:,1]
            g_inter = grad_scores[:, 0] + grad_scores[:, 1]   # (b,)
            # d(interaction)/d(sum_v_u) = sum_v_u
            # d(interaction)/d(v_ord) = val * (sum_v_u - v_ord * val)
            # d(interaction)/d(V_cat) = sum_v_u - V_cat

            # Ordinal gradients
            for j in ordinal_idx:
                val = (xb[:, j].astype(np.float32) - mu[j]) / sd[j]
                # Linear part
                g_w_ord[j, 0] = np.sum(grad_scores[:, 0] * val) + L2 * w_ord[j, 0]
                g_w_ord[j, 1] = np.sum(grad_scores[:, 1] * val) + L2 * w_ord[j, 1]
                # Interaction part
                for u in range(K):
                    sum_v_u = sum_v[:, u]
                    temp = val * (sum_v_u - v_ord[j, u] * val)
                    g_v_ord[j, u] = np.sum(g_inter * temp) + L2 * v_ord[j, u]

            # Categorical gradients
            for j in cat_idx:
                cat = xb[:, j]
                # Linear part: accumulate per category
                for c in range(C):
                    for cat_val in np.unique(cat):
                        mask = (cat == cat_val)
                        g_w_cat[j, cat_val, c] = np.sum(grad_scores[mask, c]) + L2 * w_cat[j, cat_val, c]
                # Interaction part
                for u in range(K):
                    sum_v_u = sum_v[:, u]
                    for cat_val in np.unique(cat):
                        mask = (cat == cat_val)
                        temp = sum_v_u[mask] - V_cat[j, cat_val, u]
                        g_V_cat[j, cat_val, u] = np.sum(g_inter[mask] * temp) + L2 * V_cat[j, cat_val, u]

            # Adam update
            grads = [g_bias, g_w_ord, g_v_ord, g_w_cat, g_V_cat]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    magic = 0x464D4C31  # "FML1"
    type_arr = np.array([0 if t == "ordinal" else 1 for t in types], dtype=np.int32)
    header = struct.pack("<4i", magic, d, K, C) + type_arr.tobytes()

    out = bytearray(header)
    for j in range(d):
        if types[j] == "ordinal":
            out += struct.pack("<ff", mu[j], sd[j])
            out += w_ord[j].astype("<f4").tobytes()
            out += v_ord[j].astype("<f4").tobytes()
        else:
            out += w_cat[j].astype("<f4").tobytes()
            out += V_cat[j].astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization machine inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output one byte (class index 0 or 1). */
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
    if (hd[0] != 0x464D4C31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || K <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    int32_t *types = hd + 4;
    unsigned char *p = wb + 16 + 4 * d;

    /* Allocate parameter arrays */
    float *mu = calloc(d, sizeof(float));
    float *sd = calloc(d, sizeof(float));
    float (*w_ord)[2] = calloc(d, 2 * sizeof(float));
    float (*v_ord)[K] = calloc(d, K * sizeof(float));
    float **w_cat = malloc(d * sizeof(float *));
    float **V_cat = malloc(d * sizeof(float *));
    for (int j = 0; j < d; j++) {
        if (types[j] == 0) { /* ordinal */
            memcpy(&mu[j], p, sizeof(float)); p += 4;
            memcpy(&sd[j], p, sizeof(float)); p += 4;
            memcpy(w_ord[j], p, 2 * sizeof(float)); p += 8;
            memcpy(v_ord[j], p, K * sizeof(float)); p += 4 * K;
            w_cat[j] = NULL; V_cat[j] = NULL;
        } else { /* categorical */
            w_cat[j] = (float *)p; p += 256 * 2 * sizeof(float);
            V_cat[j] = (float *)p; p += 256 * K * sizeof(float);
        }
    }
    long expected = p - wb;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = calloc(K, sizeof(float));
    float *sum_v2 = calloc(K, sizeof(float));
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        scores[0] = 0.0f; scores[1] = 0.0f;
        for (int u = 0; u < K; u++) { sum_v[u] = 0.0f; sum_v2[u] = 0.0f; }

        for (int j = 0; j < d; j++) {
            if (types[j] == 0) { /* ordinal */
                float val = (xi[j] - mu[j]) / sd[j];
                scores[0] += w_ord[j][0] * val;
                scores[1] += w_ord[j][1] * val;
                for (int u = 0; u < K; u++) {
                    float temp = val * v_ord[j][u];
                    sum_v[u] += temp;
                    sum_v2[u] += temp * temp;
                }
            } else { /* categorical */
                int cat = xi[j];
                scores[0] += w_cat[j][cat * 2 + 0];
                scores[1] += w_cat[j][cat * 2 + 1];
                for (int u = 0; u < K; u++) {
                    float temp = V_cat[j][cat * K + u];
                    sum_v[u] += temp;
                    sum_v2[u] += temp * temp;
                }
            }
        }
        float inter = 0.0f;
        for (int u = 0; u < K; u++) inter += sum_v[u] * sum_v[u] - sum_v2[u];
        inter *= 0.5f;
        scores[0] += inter;
        scores[1] += inter;

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```