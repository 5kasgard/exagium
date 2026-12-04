```hypothesis
Family: label-fm (Factorization Machine). Adult has 14 mixed ordinal/categorical columns with known interactions (e.g., education × occupation). A factorization machine captures pairwise interactions via low-rank embeddings, typically outperforming linear models on tabular data while staying faster than trees/MLPs. We use 8‑dim embeddings, Adam, and the same ordinal z‑score / categorical one‑hot encoding as label‑linear. If dev accuracy ≤ 0.8524 (label‑linear) or instructions/item ≥ 2000, the hypothesis fails.
```
```python
"""Factorization Machine for tabular label tasks (Adult).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports per‑byte lookup tables: magic 0x464D4C31, d, k, C, bias, then d×(256 linear + 256×k embed)."""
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
    d = X.shape[1]
    types = card["input"]["types"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Preprocess columns
    is_ord = []
    mu = []
    sd = []
    cat_lookup = []   # for each col: int32[256] mapping byte -> param index (-1 unseen)
    cat_sizes = []
    for j, t in enumerate(types):
        if t == "ordinal":
            is_ord.append(True)
            v = X[:, j].astype(np.float64)
            m, s = v.mean(), v.std() or 1.0
            mu.append(m)
            sd.append(s)
            cat_lookup.append(None)
            cat_sizes.append(0)
        else:
            is_ord.append(False)
            mu.append(0.0)
            sd.append(1.0)
            vals = np.unique(X[:, j])
            lut = np.full(256, -1, dtype=np.int32)
            lut[vals] = np.arange(len(vals), dtype=np.int32)
            cat_lookup.append(lut)
            cat_sizes.append(len(vals))

    # Parameters: bias, then per column (w_lin, v_emb)
    params = []
    col_param_idx = []  # (idx_w, idx_v) for each column
    # bias
    bias_arr = np.array([0.0], dtype=np.float32)
    params.append(bias_arr)
    for j in range(d):
        if is_ord[j]:
            w = rng.normal(0, 0.01, size=1).astype(np.float32)
            v = rng.normal(0, 0.01, size=K).astype(np.float32)
        else:
            n = cat_sizes[j]
            w = rng.normal(0, 0.01, size=n).astype(np.float32)
            v = rng.normal(0, 0.01, size=(n, K)).astype(np.float32)
        idx_w = len(params)
        params.append(w)
        idx_v = len(params)
        params.append(v)
        col_param_idx.append((idx_w, idx_v))

    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    idx_all = np.arange(n)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            bs = len(idx)

            # Forward
            linear_sum = np.full(bs, bias_arr[0], dtype=np.float32)
            emb_sum = np.zeros((bs, K), dtype=np.float32)
            sum_v_sq = np.zeros((bs, K), dtype=np.float32)
            emb_parts = []
            lin_parts = []
            cat_indices_list = []

            for j in range(d):
                if is_ord[j]:
                    xn = (xb[:, j].astype(np.float32) - mu[j]) / sd[j]
                    idx_w, idx_v = col_param_idx[j]
                    w = params[idx_w][0]
                    v_emb = params[idx_v]
                    lp = xn * w
                    ep = xn[:, None] * v_emb[None, :]
                    cat_indices_list.append(None)
                else:
                    idx_w, idx_v = col_param_idx[j]
                    w = params[idx_w]
                    v_emb = params[idx_v]
                    indices = cat_lookup[j][xb[:, j]]
                    cat_indices_list.append(indices)
                    mask = indices >= 0
                    lp = np.zeros(bs, dtype=np.float32)
                    ep = np.zeros((bs, K), dtype=np.float32)
                    if np.any(mask):
                        lp[mask] = w[indices[mask]]
                        ep[mask] = v_emb[indices[mask]]
                linear_sum += lp
                emb_sum += ep
                sum_v_sq += ep * ep
                lin_parts.append(lp)
                emb_parts.append(ep)

            inter = 0.5 * np.sum(emb_sum * emb_sum - sum_v_sq, axis=1)
            logits = linear_sum + inter
            probs = 1.0 / (1.0 + np.exp(-logits))
            dlogit = probs - yb  # (bs,)

            # Gradients
            grads = [np.zeros_like(p) for p in params]
            # bias
            grads[0][0] = np.sum(dlogit)
            for j in range(d):
                idx_w, idx_v = col_param_idx[j]
                if is_ord[j]:
                    xn = (xb[:, j].astype(np.float32) - mu[j]) / sd[j]
                    # w_lin grad
                    grads[idx_w][0] += np.sum(dlogit * xn)
                    # v_emb grad
                    gv = (dlogit[:, None] * (emb_sum - emb_parts[j])) * xn[:, None]
                    grads[idx_v] += gv.sum(axis=0)
                else:
                    indices = cat_indices_list[j]
                    mask = indices >= 0
                    if np.any(mask):
                        idx = indices[mask]
                        np.add.at(grads[idx_w], idx, dlogit[mask])
                        gv = dlogit[mask, None] * (emb_sum[mask] - emb_parts[j][mask])
                        np.add.at(grads[idx_v], idx, gv)

            # L2 regularization
            for p, g in zip(params, grads):
                g += L2 * p

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] *= 0.9
                m[i] += 0.1 * g
                v[i] *= 0.999
                v[i] += 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Build lookup tables for inference
    lin_tables = []
    emb_tables = []
    for j in range(d):
        lt = np.zeros(256, dtype=np.float32)
        et = np.zeros((256, K), dtype=np.float32)
        if is_ord[j]:
            idx_w, idx_v = col_param_idx[j]
            w = params[idx_w][0]
            v = params[idx_v]
            for val in range(256):
                xn = (val - mu[j]) / sd[j]
                lt[val] = w * xn
                et[val] = v * xn
        else:
            idx_w, idx_v = col_param_idx[j]
            w = params[idx_w]
            v = params[idx_v]
            lut = cat_lookup[j]
            for val in range(256):
                idx = lut[val]
                if idx >= 0:
                    lt[val] = w[idx]
                    et[val] = v[idx]
        lin_tables.append(lt)
        emb_tables.append(et)

    # Write weights.bin
    # header: magic, d, K, C (int32), bias (float32)
    out = struct.pack("<4if", 0x464D4C31, d, K, C, bias_arr[0])
    for j in range(d):
        out += lin_tables[j].astype("<f4").tobytes()
        out += emb_tables[j].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for tabular label tasks.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (d=14). Output: 1 byte class (0/1). */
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
    if (nw < 20 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K < 1 || K > 64) { fprintf(stderr, "bad header\n"); return 3; }
    float bias = *(float *)(hd + 4);
    const float *lin = (const float *)(hd + 5);                // d * 256
    const float *emb = lin + (long)d * 256;                    // d * 256 * K
    long expected = 20 + (long)d * 256 * 4 * (1 + K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = calloc(K, sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float linear = bias;
        memset(emb_sum, 0, K * sizeof(float));
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            linear += lin[(long)j * 256 + v];
            const float *ej = emb + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) emb_sum[f] += ej[f];
        }
        float inter = 0.0f;
        for (int f = 0; f < K; f++) inter += emb_sum[f] * emb_sum[f];
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *ej = emb + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) inter -= ej[f] * ej[f];
        }
        inter *= 0.5f;
        float logit = linear + inter;
        float prob = 1.0f / (1.0f + expf(-logit));
        unsigned char pred = prob > 0.5f ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```