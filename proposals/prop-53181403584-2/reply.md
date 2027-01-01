```hypothesis
Factorization Machines (FM) explicitly model pairwise feature interactions via low-rank embeddings, which suits the Adult dataset's mix of 6 ordinal and 8 categorical features. Unlike linear models (no interactions) or MLPs (dense uninterpretable interactions), FMs capture cross-feature effects efficiently with O(d·k) inference (d=14, k=8). The one-hot categorical encoding yields ~108 active dimensions; FM's factorized interactions should outperform label-linear (0.8524) and approach label-gbdt (0.8664) at ~500 instructions/item. If dev accuracy ≤ 0.855 or instructions/item ≥ 2000, the approach fails.
```
```python
"""Factorization Machine for tabular label tasks with mixed ordinal/categorical bytes.
python3 -s -P train.py card.json train.in train.key weights.bin
Exports: magic 0x464D5F31, d, k, C=1; float32 bias; float32 w_lin[d][256]; float32 v_emb[d][256][k].
Ordinal features are pre-scaled by (val-mu)/sd into the lookup tables; categorical used directly."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2_LIN, L2_EMB, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 1e-4, 256, 300000, 50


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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # 0 or 1
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Compute mu, sd for ordinal features
    mu = np.zeros(d, np.float64)
    sd = np.ones(d, np.float64)
    is_ord = np.array([t == "ordinal" for t in types], dtype=bool)
    for j in range(d):
        if is_ord[j]:
            v = X[:, j].astype(np.float64)
            mu[j], sd[j] = v.mean(), v.std() or 1.0

    # Parameters: raw (pre-scaling for ordinal)
    w_lin_ord = np.zeros(d, np.float32)           # only used where is_ord
    w_lin_cat = np.zeros((d, 256), np.float32)    # only used where not is_ord
    v_emb_ord = rng.uniform(-0.01, 0.01, (d, K)).astype(np.float32)
    v_emb_cat = rng.uniform(-0.01, 0.01, (d, 256, K)).astype(np.float32)
    bias = np.float32(math.log((y == 1).sum() / (y == 0).sum()))

    # Adam state
    params = [w_lin_ord, w_lin_cat, v_emb_ord, v_emb_cat, bias[None]]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d) uint8
            yb = y[idx]          # (B,) int64
            B = len(idx)

            # Forward
            lin = np.full(B, bias, np.float32)
            sum_emb = np.zeros((B, K), np.float32)
            sum_emb_sq = np.zeros((B, K), np.float32)

            for j in range(d):
                vals = xb[:, j]
                if is_ord[j]:
                    x = (vals.astype(np.float32) - np.float32(mu[j])) / np.float32(sd[j])
                    lin += w_lin_ord[j] * x
                    v = v_emb_ord[j]  # (K,)
                    sum_emb += x[:, None] * v[None, :]
                    sum_emb_sq += (x[:, None] ** 2) * (v[None, :] ** 2)
                else:
                    lin += w_lin_cat[j, vals]
                    v = v_emb_cat[j, vals]  # (B, K)
                    sum_emb += v
                    sum_emb_sq += v * v

            inter = 0.5 * np.sum(sum_emb * sum_emb - sum_emb_sq, axis=1)
            score = lin + inter
            p = 1.0 / (1.0 + np.exp(-score))
            grad = (p - yb).astype(np.float32)  # dL/dscore

            # Gradients
            g_bias = grad.mean()
            g_w_lin_ord = np.zeros(d, np.float32)
            g_w_lin_cat = np.zeros((d, 256), np.float32)
            g_v_emb_ord = np.zeros((d, K), np.float32)
            g_v_emb_cat = np.zeros((d, 256, K), np.float32)

            for j in range(d):
                vals = xb[:, j]
                if is_ord[j]:
                    x = (vals.astype(np.float32) - np.float32(mu[j])) / np.float32(sd[j])
                    g_w_lin_ord[j] = np.dot(grad, x) / B + L2_LIN * w_lin_ord[j]
                    # d(inter)/d(v_emb_ord[j,f]) = sum_i grad_i * x_i * (sum_emb_i[f] - v_f * x_i)
                    for f in range(K):
                        g_v_emb_ord[j, f] = np.dot(grad * x, sum_emb[:, f] - v_emb_ord[j, f] * x) / B + L2_EMB * v_emb_ord[j, f]
                else:
                    # categorical: accumulate per category
                    for c in range(256):
                        mask = (vals == c)
                        if not np.any(mask):
                            continue
                        mc = np.sum(mask)
                        g_w_lin_cat[j, c] = np.dot(grad[mask], np.ones(mc, np.float32)) / B + L2_LIN * w_lin_cat[j, c]
                        for f in range(K):
                            g_v_emb_cat[j, c, f] = (np.dot(grad[mask], sum_emb[mask, f] - v_emb_cat[j, c, f]) / B
                                                   + L2_EMB * v_emb_cat[j, c, f])

            grads = [g_w_lin_ord, g_w_lin_cat, g_v_emb_ord, g_v_emb_cat, g_bias[None]]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Precompute lookup tables for inference: w_lin[j][val], v_emb[j][val][f]
    w_lin = np.zeros((d, 256), np.float32)
    v_emb = np.zeros((d, 256, K), np.float32)
    for j in range(d):
        if is_ord[j]:
            for val in range(256):
                x = (val - mu[j]) / sd[j]
                w_lin[j, val] = w_lin_ord[j] * x
                v_emb[j, val] = v_emb_ord[j] * x
        else:
            w_lin[j] = w_lin_cat[j]
            v_emb[j] = v_emb_cat[j]

    # Export
    magic = 0x464D5F31  # 'FM_1'
    C = 1
    hdr = struct.pack("<4i", magic, d, K, C)
    out = hdr + struct.pack("<f", bias) + w_lin.astype("<f4").tobytes() + v_emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (original features). Output: 1 byte class (0/1). */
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
    if (nw < 16 || hd[0] != 0x464D5F31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 1 || d < 1 || d > 256 || K < 1 || K > 64) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 * (1L + K);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *w_lin = p + 1;
    const float *v_emb = w_lin + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * K);
    float *sum_emb_sq = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin = bias;
        for (int f = 0; f < K; f++) { sum_emb[f] = 0.0f; sum_emb_sq[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            lin += w_lin[(long)j * 256 + v];
            const float *ve = v_emb + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float ev = ve[f];
                sum_emb[f] += ev;
                sum_emb_sq[f] += ev * ev;
            }
        }

        float inter = 0.0f;
        for (int f = 0; f < K; f++) {
            float se = sum_emb[f];
            inter += se * se - sum_emb_sq[f];
        }
        inter *= 0.5f;
        float score = lin + inter;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```