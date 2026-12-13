```hypothesis
We propose a Factorization Machine (FM) with latent dimension 8 (family "label-fm"). FM captures pairwise feature interactions efficiently, which is crucial for tabular data like Adult where interactions between categorical features (e.g., education and occupation) are predictive. It adds only ~32k parameters (vs label-linear's ~5k) and computes interactions in O(k*d) per sample, so inference cost remains low (similar to a small MLP). If dev accuracy does not exceed label-linear (0.8524) or cost exceeds label-mlp16 (2325 Ir/item), the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks: ./train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only. Encodes ordinal as z-scored continuous, categorical as one-hot.
FM: y = w0 + sum w_i x_i + 0.5*(||sum x_i v_i||^2 - sum x_i^2||v_i||^2) per class. k=8, Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic 0x464D3231, d, k, C, types[14], then per feature: ordinal->mean,std, w[C], v[C][k], norm_v[C]; categorical->w[C][256], v[C][256][k], norm_v[C][256]; then bias[C]."""
import json, math, struct, sys

import numpy as np

K = 8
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
    types = card["input"]["types"]
    d = len(types)
    ordinal_idx = [i for i, t in enumerate(types) if t == "ordinal"]
    cat_idx = [i for i, t in enumerate(types) if t == "categorical"]
    d_ord = len(ordinal_idx)
    d_cat = len(cat_idx)

    rng = np.random.default_rng(SEED)

    # Precompute ordinal stats
    ord_mean = np.zeros(d_ord, np.float32)
    ord_std = np.ones(d_ord, np.float32)
    for oi, fi in enumerate(ordinal_idx):
        v = X[:, fi].astype(np.float32)
        m = v.mean()
        s = v.std()
        ord_mean[oi] = m
        ord_std[oi] = s if s > 0 else 1.0

    # Initialize parameters
    bias = np.zeros(C, np.float32)
    ord_w = np.zeros((d_ord, C), np.float32)
    ord_v = rng.normal(0, 0.01, (d_ord, C, K)).astype(np.float32)
    ord_norm_v = np.sum(ord_v * ord_v, axis=2)  # (d_ord, C)

    cat_w = np.zeros((d_cat, 256, C), np.float32)
    cat_v = rng.normal(0, 0.01, (d_cat, 256, C, K)).astype(np.float32)
    cat_norm_v = np.sum(cat_v * cat_v, axis=3)  # (d_cat, 256, C)

    params = [bias, ord_w, ord_v, cat_w, cat_v]
    shapes = [p.shape for p in params]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]  # (B, 14)
            yb = y[idx]  # (B,)
            B = len(idx)

            # Forward
            # ordinal features: (B, d_ord)
            x_ord = np.zeros((B, d_ord), np.float32)
            for oi, fi in enumerate(ordinal_idx):
                x_ord[:, oi] = (xb[:, fi].astype(np.float32) - ord_mean[oi]) / ord_std[oi]

            # categorical features: indices (B, d_cat)
            x_cat = xb[:, cat_idx].astype(np.int32)

            # Scores per class: (B, C)
            scores = np.zeros((B, C), np.float32)
            for c in range(C):
                sc = bias[c] + np.dot(x_ord, ord_w[:, c])
                # categorical linear
                for ci in range(d_cat):
                    sc += cat_w[ci, x_cat[:, ci], c]
                scores[:, c] = sc

            # Interaction
            S = np.zeros((B, C, K), np.float32)
            Q = np.zeros((B, C), np.float32)
            for c in range(C):
                # ordinal
                for oi in range(d_ord):
                    x = x_ord[:, oi, None]  # (B,1)
                    v = ord_v[oi, c]        # (K,)
                    S[:, c] += x * v
                    Q[:, c] += (x_ord[:, oi] ** 2) * ord_norm_v[oi, c]
                # categorical
                for ci in range(d_cat):
                    idx_cat = x_cat[:, ci]  # (B,)
                    S[:, c] += cat_v[ci, idx_cat, c]
                    Q[:, c] += cat_norm_v[ci, idx_cat, c]
                inter = 0.5 * (np.sum(S[:, c] * S[:, c], axis=1) - Q[:, c])
                scores[:, c] += inter

            # Softmax cross-entropy
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_scores = probs / B  # (B, C)

            # Backward
            grad_bias = np.zeros(C, np.float32)
            grad_ord_w = np.zeros((d_ord, C), np.float32)
            grad_ord_v = np.zeros((d_ord, C, K), np.float32)
            grad_cat_w = np.zeros((d_cat, 256, C), np.float32)
            grad_cat_v = np.zeros((d_cat, 256, C, K), np.float32)

            for c in range(C):
                g = grad_scores[:, c]  # (B,)
                grad_bias[c] = g.sum()
                # ordinal linear
                grad_ord_w[:, c] = np.dot(x_ord.T, g)
                # categorical linear
                for ci in range(d_cat):
                    np.add.at(grad_cat_w[ci, :, c], x_cat[:, ci], g)

                # Interaction gradients
                # d(inter)/dS = S, d(inter)/dQ = -0.5
                # For ordinal: contrib = x * v, so dS/dv = x, dQ/dv = 2 * x^2 * v
                # For categorical: contrib = v, so dS/dv = 1, dQ/dv = 2 * v
                for oi in range(d_ord):
                    x = x_ord[:, oi]  # (B,)
                    # dscore/dv = g * (S - x[:,None]*v)  (per sample)
                    # We accumulate over batch
                    S_c = S[:, c]  # (B, K)
                    v = ord_v[oi, c]  # (K,)
                    # g * (S_c - x[:,None]*v) summed over batch
                    grad_ord_v[oi, c] += np.dot(g, S_c - x[:, None] * v)
                for ci in range(d_cat):
                    idx_cat = x_cat[:, ci]
                    S_c = S[:, c]  # (B, K)
                    # For each category value, accumulate g * (S_c - v_cat)
                    # We'll use np.add.at on grad_cat_v[ci, :, c]
                    for b in range(B):
                        v_cat = cat_v[ci, idx_cat[b], c]
                        grad_cat_v[ci, idx_cat[b], c] += g[b] * (S_c[b] - v_cat)

            grads = [grad_bias, grad_ord_w, grad_ord_v, grad_cat_w, grad_cat_v]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

            # Update norms
            ord_norm_v = np.sum(ord_v * ord_v, axis=2)
            cat_norm_v = np.sum(cat_v * cat_v, axis=3)

    # Write weights
    # magic, d, k, C
    out = struct.pack("<4i", 0x464D3231, d, K, C)
    # types (14 bytes)
    type_bytes = bytearray(1 if t == "categorical" else 0 for t in types)
    out += type_bytes
    # per feature
    for fi in range(d):
        if types[fi] == "ordinal":
            oi = ordinal_idx.index(fi)
            out += struct.pack("<2f", ord_mean[oi], ord_std[oi])
            for c in range(C):
                out += struct.pack("<f", ord_w[oi, c])
                out += ord_v[oi, c].astype("<f4").tobytes()
                out += struct.pack("<f", ord_norm_v[oi, c])
        else:
            ci = cat_idx.index(fi)
            for c in range(C):
                out += cat_w[ci, :, c].astype("<f4").tobytes()
                out += cat_v[ci, :, c].astype("<f4").tobytes()
                out += cat_norm_v[ci, :, c].astype("<f4").tobytes()
    # biases
    out += bias.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes. Output: 1 byte class index (0 or 1). */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 16 || hd[0] != 0x464D3231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || C != 2 || K != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }
    unsigned char *types = (unsigned char *)(hd + 4);
    float *data = (float *)(types + d);
    float *end = (float *)(wbuf + nw);

    // We'll store pointers for each feature
    float *ord_mean[14] = {0}, *ord_std[14] = {0};
    float *ord_w[14][2] = {{0}}, *ord_v[14][2] = {{0}}, *ord_norm_v[14][2] = {{0}};
    float *cat_w[14][2] = {{0}}, *cat_v[14][2] = {{0}}, *cat_norm_v[14][2] = {{0}};

    for (int fi = 0; fi < d; fi++) {
        if (types[fi] == 0) { // ordinal
            ord_mean[fi] = data++; ord_std[fi] = data++;
            for (int c = 0; c < C; c++) {
                ord_w[fi][c] = data++;
                ord_v[fi][c] = data; data += K;
                ord_norm_v[fi][c] = data++;
            }
        } else { // categorical
            for (int c = 0; c < C; c++) {
                cat_w[fi][c] = data; data += 256;
                cat_v[fi][c] = data; data += 256 * K;
                cat_norm_v[fi][c] = data; data += 256;
            }
        }
    }
    float *bias = data; data += C;
    if (data != end) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float scores[2] = {bias[0], bias[1]};
        float S[2][8] = {{0}};
        float Q[2] = {0};

        for (int fi = 0; fi < d; fi++) {
            if (types[fi] == 0) { // ordinal
                float xval = (xi[fi] - *ord_mean[fi]) / *ord_std[fi];
                for (int c = 0; c < C; c++) {
                    scores[c] += *ord_w[fi][c] * xval;
                    for (int u = 0; u < K; u++) S[c][u] += xval * ord_v[fi][c][u];
                    Q[c] += xval * xval * *ord_norm_v[fi][c];
                }
            } else { // categorical
                int idx = xi[fi];
                for (int c = 0; c < C; c++) {
                    scores[c] += cat_w[fi][c][idx];
                    for (int u = 0; u < K; u++) S[c][u] += cat_v[fi][c][idx * K + u];
                    Q[c] += cat_norm_v[fi][c][idx];
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float dot = 0;
            for (int u = 0; u < K; u++) dot += S[c][u] * S[c][u];
            scores[c] += 0.5f * (dot - Q[c]);
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```