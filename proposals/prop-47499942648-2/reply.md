```hypothesis
Factorization Machines (FM) capture pairwise feature interactions via low-rank embeddings, which are crucial for tabular data like Adult where combinations of categorical features (e.g., education × occupation) strongly predict income. FM adds only O(d·k) parameters over linear models (d=14 features, k=8 embedding size) and computes interactions in O(d·k) time using the (∑x_i v_i)² trick. This should beat label-linear (0.8524) by modeling interactions while staying far cheaper than label-mlp16 (2325 Ir/item) or label-gbdt (7570 Ir/item). If dev accuracy ≤ 0.8524 or inference cost > 1500 Ir/item, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen after informal tuning on the 20% tail of train.in)
K = 8                     # embedding size
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
SAMPLES = 600_000
MAX_EPOCHS = 100
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

MAGIC = 0x464D4C31        # "FML1" little-endian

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
    C = card["classes"]
    types = card["input"]["types"]

    # Compute normalization for ordinal features
    mu = np.zeros(d, dtype=np.float32)
    sd = np.ones(d, dtype=np.float32)
    is_ord = []
    for j, t in enumerate(types):
        if t == "ordinal":
            is_ord.append(True)
            v = X[:, j].astype(np.float64)
            mu[j] = v.mean()
            sd[j] = v.std() or 1.0
        else:
            is_ord.append(False)

    rng = np.random.default_rng(SEED)

    # Parameter shapes per class:
    # bias: (C,)
    # linear_ord: (C, d_ord)  where d_ord = number of ordinal features
    # linear_cat: list of length d, each (C, 256) for categorical
    # emb_ord: (C, d_ord, K)
    # emb_cat: list of length d, each (C, 256, K) for categorical

    d_ord = sum(is_ord)
    ord_idx = [j for j, t in enumerate(is_ord) if t]
    cat_idx = [j for j, t in enumerate(is_ord) if not t]

    # Initialize parameters
    bias = np.zeros(C, dtype=np.float32)
    linear_ord = rng.normal(0, 0.01, (C, d_ord)).astype(np.float32)
    linear_cat = [rng.normal(0, 0.01, (C, 256)).astype(np.float32) for _ in cat_idx]
    emb_ord = rng.normal(0, 1.0/math.sqrt(K), (C, d_ord, K)).astype(np.float32)
    emb_cat = [rng.normal(0, 1.0/math.sqrt(K), (C, 256, K)).astype(np.float32) for _ in cat_idx]

    params = [bias, linear_ord] + linear_cat + [emb_ord] + emb_cat
    shapes = [p.shape for p in params]

    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    idx_all = np.arange(n)

    for _ in range(epochs):
        rng.shuffle(idx_all)
        for s in range(0, n, BATCH):
            idx = idx_all[s:s+BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(idx)

            # Forward pass for all classes
            logits = np.zeros((B, C), dtype=np.float32)
            sum_emb = np.zeros((B, C, K), dtype=np.float32)
            sum_emb_sq = np.zeros((B, C, K), dtype=np.float32)

            # Add bias
            logits += bias

            # Ordinal features
            for oi, j in enumerate(ord_idx):
                x = (xb[:, j].astype(np.float32) - mu[j]) / sd[j]   # (B,)
                # linear
                logits += x[:, None] * linear_ord[:, oi]            # (B, C)
                # interaction accumulators
                sum_emb += x[:, None, None] * emb_ord[:, oi, :]     # (B, C, K)
                sum_emb_sq += (x[:, None, None] ** 2) * (emb_ord[:, oi, :] ** 2)

            # Categorical features
            for ci, j in enumerate(cat_idx):
                cat = xb[:, j]                                     # (B,) int
                # linear: gather
                logits += linear_cat[ci][:, cat].T                  # (B, C)
                # embeddings: gather
                e = emb_cat[ci][:, cat, :]                          # (C, B, K) -> transpose to (B, C, K)
                sum_emb += e.transpose(1, 0, 2)
                sum_emb_sq += (e ** 2).transpose(1, 0, 2)

            # Interaction term
            inter = 0.5 * (np.sum(sum_emb ** 2, axis=2) - np.sum(sum_emb_sq, axis=2))  # (B, C)
            logits += inter

            # Softmax + cross-entropy gradient
            max_logit = np.max(logits, axis=1, keepdims=True)
            exp_logit = np.exp(logits - max_logit)
            probs = exp_logit / np.sum(exp_logit, axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = (probs / B).astype(np.float32)                # (B, C)

            # Backward pass
            grads = [np.zeros_like(p) for p in params]

            # Bias gradient
            grads[0] = np.sum(dlogits, axis=0)                      # (C,)

            # Ordinal features
            param_idx = 1
            for oi, j in enumerate(ord_idx):
                x = (xb[:, j].astype(np.float32) - mu[j]) / sd[j]   # (B,)
                # linear_ord gradient
                grads[param_idx] = (dlogits.T @ x).astype(np.float32)  # (C,)
                param_idx += 1

            # Categorical linear gradients
            for ci, j in enumerate(cat_idx):
                cat = xb[:, j]
                g = np.zeros((C, 256), dtype=np.float32)
                for c in range(C):
                    np.add.at(g[c], cat, dlogits[:, c])
                grads[param_idx] = g
                param_idx += 1

            # Embedding gradients
            # emb_ord
            g_emb_ord = np.zeros((C, d_ord, K), dtype=np.float32)
            for oi, j in enumerate(ord_idx):
                x = (xb[:, j].astype(np.float32) - mu[j]) / sd[j]   # (B,)
                # dlogits * (sum_emb - x * emb_ord) * x
                diff = sum_emb[:, :, :] - x[:, None, None] * emb_ord[:, oi, :]  # (B, C, K)
                g = (dlogits[:, :, None] * diff * x[:, None, None]).sum(axis=0)  # (C, K)
                g_emb_ord[:, oi, :] = g
            grads[param_idx] = g_emb_ord
            param_idx += 1

            # emb_cat
            for ci, j in enumerate(cat_idx):
                cat = xb[:, j]
                g_emb = np.zeros((C, 256, K), dtype=np.float32)
                for c in range(C):
                    dc = dlogits[:, c]                              # (B,)
                    v = sum_emb[:, c, :]                            # (B, K)
                    e = emb_cat[ci][c, cat, :]                      # (B, K)
                    diff = v - e                                    # (B, K)
                    for k in range(K):
                        np.add.at(g_emb[c, :, k], cat, dc * diff[:, k])
                grads[param_idx] = g_emb
                param_idx += 1

            # L2 regularization
            for i, p in enumerate(params):
                if i == 0:  # bias no L2
                    continue
                grads[i] += L2 * p

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Pack weights.bin
    # Header: magic, d, K, C
    # Then for each feature: type (0=ordinal,1=categorical)
    # Then for each ordinal feature: mu, sd (float32)
    # Then for each class:
    #   bias (float32)
    #   For each feature in order 0..d-1:
    #       if ordinal: linear weight (float32), embedding vector (K float32)
    #       if categorical: 256 linear weights, 256*K embedding floats

    out = bytearray()
    out += struct.pack("<4i", MAGIC, d, K, C)
    # Feature types
    for t in types:
        out += struct.pack("<b", 0 if t == "ordinal" else 1)
    # Ordinal normalization
    for j in range(d):
        if types[j] == "ordinal":
            out += struct.pack("<ff", mu[j], sd[j])

    # Parameters per class
    for c in range(C):
        out += struct.pack("<f", bias[c])
        oi = 0
        ci = 0
        for j in range(d):
            if types[j] == "ordinal":
                out += struct.pack("<f", linear_ord[c, oi])
                out += emb_ord[c, oi].astype("<f4").tobytes()
                oi += 1
            else:
                out += linear_cat[ci][c].astype("<f4").tobytes()
                out += emb_cat[ci][c].astype("<f4").tobytes()
                ci += 1

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    const uint8_t *p = wb;
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = p[0] | p[1] << 8 | p[2] << 16 | p[3] << 24;
    if (magic != 0x464D4C31) { fprintf(stderr, "bad magic\n"); return 3; }
    p += 4;
    int d = p[0] | p[1] << 8 | p[2] << 16 | p[3] << 24; p += 4;
    int K = p[0] | p[1] << 8 | p[2] << 16 | p[3] << 24; p += 4;
    int C = p[0] | p[1] << 8 | p[2] << 16 | p[3] << 24; p += 4;
    if (C < 1 || C > 256 || d != 14) { fprintf(stderr, "bad header\n"); return 3; }

    // Feature types
    uint8_t *ftype = (uint8_t *)p; p += d;
    // Ordinal normalization
    float *mu = (float *)p; p += 4 * d; // only ordinal used, but we allocated for all
    float *sd = (float *)p; p += 4 * d;

    // Pointers to parameters per class
    const float **bias = malloc(C * sizeof(float *));
    const float **lin_ord = malloc(C * sizeof(float *));
    const float **emb_ord = malloc(C * sizeof(float *));
    const float **lin_cat = malloc(C * sizeof(float *));
    const float **emb_cat = malloc(C * sizeof(float *));

    int oi = 0, ci = 0;
    for (int c = 0; c < C; c++) {
        bias[c] = (const float *)p; p += 4;
        lin_ord[c] = malloc(d * sizeof(float)); // we'll store only ordinal slots
        emb_ord[c] = malloc(d * K * sizeof(float));
        lin_cat[c] = malloc(256 * d * sizeof(float)); // over-allocate, but we index by feature
        emb_cat[c] = malloc(256 * K * d * sizeof(float));
        oi = 0; ci = 0;
        for (int j = 0; j < d; j++) {
            if (ftype[j] == 0) { // ordinal
                lin_ord[c][j] = *((const float *)p); p += 4;
                memcpy((float *)emb_ord[c] + j * K, p, 4 * K); p += 4 * K;
            } else { // categorical
                lin_cat[c][j] = (float *)p; p += 4 * 256;
                emb_cat[c][j] = (float *)p; p += 4 * 256 * K;
            }
        }
    }
    if (p - wb != nw) { fprintf(stderr, "weight size mismatch: %ld vs %ld\n", p - wb, nw); return 3; }

    float *sum_emb = malloc(N ? N * C * K * sizeof(float) : 0); // not needed per item, we reuse
    float *sum_emb_sq = malloc(N ? N * C * K * sizeof(float) : 0);
    // We'll process one item at a time to avoid large allocations
    float *se = malloc(C * K * sizeof(float));
    float *sesq = malloc(C * K * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            scores[c] = bias[c][0];
            memset(se + c * K, 0, K * sizeof(float));
            memset(sesq + c * K, 0, K * sizeof(float));
        }

        for (int j = 0; j < d; j++) {
            if (ftype[j] == 0) { // ordinal
                float xval = (xi[j] - mu[j]) / sd[j];
                for (int c = 0; c < C; c++) {
                    scores[c] += xval * lin_ord[c][j];
                    const float *e = emb_ord[c] + j * K;
                    for (int u = 0; u < K; u++) {
                        float v = xval * e[u];
                        se[c * K + u] += v;
                        sesq[c * K + u] += v * v;
                    }
                }
            } else { // categorical
                int idx = xi[j];
                for (int c = 0; c < C; c++) {
                    scores[c] += lin_cat[c][j][idx];
                    const float *e = emb_cat[c][j] + idx * K;
                    for (int u = 0; u < K; u++) {
                        float v = e[u];
                        se[c * K + u] += v;
                        sesq[c * K + u] += v * v;
                    }
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int u = 0; u < K; u++) {
                float s = se[c * K + u];
                inter += 0.5f * (s * s - sesq[c * K + u]);
            }
            scores[c] += inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```