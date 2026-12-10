```hypothesis
Family: label-fm (Factorization Machine). Adult income has strong feature interactions (education×occupation, age×hours, marital×sex) that linear models miss. FM captures all pairwise interactions via low-rank latent vectors (rank=8), adding only ~2× the params of linear. It should beat label-linear (0.8524) and approach label-mlp16 (0.8591) at lower CPU cost (O(d·rank) vs O(d·H)). Failure: if dev accuracy ≤0.853 or latency ≥label-mlp16, interactions aren't valuable here or rank is too small.
```
```python
"""Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: ordinal z-scored (1 feat), categorical one-hot (n_feats). FM: bias + linear + pairwise (rank=8).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic seed=1.
Exports: magic 0x464D3130, d, k, rank, C; float32 linear[d][256][C], latent_sum[d][256][rank],
latent_sq[d][256][rank], bias[C]."""
import json, math, struct, sys

import numpy as np

RANK = 8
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
    d = card["input"]["bytes"]
    types = card["input"]["types"]

    rng = np.random.default_rng(SEED)

    # Build encoding: for each column, map byte value -> feature index and value (1.0 for cat, zscore for ord)
    enc_feat_idx = []   # list of (256,) int: feature index for each byte value, -1 for unseen cat
    enc_feat_val = []   # list of (256,) float: feature value (1.0 or zscore)
    feat_col = []       # feature index -> column
    feat_is_cat = []    # feature index -> bool
    n_feats = 0
    for j, t in enumerate(types):
        idx = np.full(256, -1, dtype=np.int32)
        val = np.zeros(256, dtype=np.float32)
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            z = (np.arange(256, dtype=np.float64) - mu) / sd
            idx[:] = n_feats
            val[:] = z.astype(np.float32)
            feat_col.append(j)
            feat_is_cat.append(False)
            n_feats += 1
        else:
            vals = np.unique(X[:, j])
            for v in vals:
                idx[v] = n_feats
                val[v] = 1.0
                feat_col.append(j)
                feat_is_cat.append(True)
                n_feats += 1
            # unseen (255) stays -1, val 0
        enc_feat_idx.append(idx)
        enc_feat_val.append(val)

    k = n_feats
    # Params: W[C, k], V[k, rank], bias[C]
    W = (rng.uniform(-1, 1, (C, k)) * math.sqrt(6.0 / k)).astype(np.float32)
    V = (rng.uniform(-1, 1, (k, RANK)) * math.sqrt(6.0 / (k + RANK))).astype(np.float32)
    bias = np.zeros(C, np.float32)
    params = [W, V, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute per-example feature matrix (sparse: list of (feat_idx, feat_val) per example)
    # But for speed, we'll use dense Z [n, k] since k is small (~100)
    Z = np.zeros((X.shape[0], k), dtype=np.float32)
    for j in range(d):
        idx = enc_feat_idx[j]
        val = enc_feat_val[j]
        for v in range(256):
            if idx[v] >= 0:
                Z[X[:, j] == v, idx[v]] = val[v]

    n = Z.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            bsz = len(yy)

            # Forward: scores = bias + z@W.T + 0.5 * sum_r( (z@V[:,r])^2 - z^2@V[:,r]^2 )
            lin = z @ W.T + bias  # [bsz, C]
            zV = z @ V  # [bsz, RANK]
            z2 = z * z
            V2 = V * V
            zV2 = z2 @ V2  # [bsz, RANK]
            inter = 0.5 * np.sum(zV * zV - zV2, axis=1, keepdims=True)  # [bsz, 1]
            scores = lin + inter  # [bsz, C]

            # Softmax grad
            scores_max = scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores - scores_max)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yy] -= 1.0
            g = (probs / bsz).astype(np.float32)  # [bsz, C]

            # Gradients
            # dL/dW = z.T @ g + L2*W
            # dL/dV = z.T @ (g_sum * zV) - z2.T @ (g_sum * V) + L2*V  where g_sum = sum_c g[:,c] (broadcast)
            # dL/dbias = sum g
            g_sum = g.sum(axis=1)  # [bsz]
            grad_W = z.T @ g + L2 * W
            grad_bias = g.sum(axis=0)
            # For V: d(inter)/dV_ir = xi * (S_r - V_ir * xi) where S_r = sum_i V_ir xi
            # So dL/dV_ir = sum_ex g_sum[ex] * xi[ex] * (S_r[ex] - V_ir * xi[ex]) + L2*V_ir
            # = z.T @ (g_sum[:,None] * zV) - z2.T @ (g_sum[:,None] * V) + L2*V
            grad_V = z.T @ (g_sum[:, None] * zV) - z2.T @ (g_sum[:, None] * V) + L2 * V

            grads = [grad_W, grad_V, grad_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Precompute lookup tables for inference: per column j, byte value v -> contributions
    # linear_table[j][v][c] = sum_{feat in col j} W[c, feat] * val(feat, v)
    # latent_sum_table[j][v][r] = sum_{feat in col j} V[feat, r] * val(feat, v)
    # latent_sq_table[j][v][r] = sum_{feat in col j} V[feat, r]^2 * val(feat, v)^2
    linear_table = np.zeros((d, 256, C), dtype=np.float32)
    latent_sum_table = np.zeros((d, 256, RANK), dtype=np.float32)
    latent_sq_table = np.zeros((d, 256, RANK), dtype=np.float32)

    for j in range(d):
        idx = enc_feat_idx[j]
        val = enc_feat_val[j]
        for v in range(256):
            fi = idx[v]
            if fi >= 0:
                fv = val[v]
                linear_table[j, v] = W[:, fi] * fv
                latent_sum_table[j, v] = V[fi] * fv
                latent_sq_table[j, v] = (V[fi] * V[fi]) * (fv * fv)

    # Write weights
    magic = 0x464D3130  # 'FM10'
    hdr = struct.pack("<5i", magic, d, k, RANK, C)
    out = hdr
    out += linear_table.astype("<f4").tobytes()
    out += latent_sum_table.astype("<f4").tobytes()
    out += latent_sq_table.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()

    # Verify size
    expected = 20 + 4 * (d * 256 * C + d * 256 * RANK + d * 256 * RANK + C)
    assert len(out) == expected, f"size mismatch {len(out)} != {expected}"

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (argmax). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 20 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], rank = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d < 1 || rank < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * C + (long)d * 256 * rank * 2 + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *lin = (const float *)(hd + 5);
    const float *lat_sum = lin + (long)d * 256 * C;
    const float *lat_sq = lat_sum + (long)d * 256 * rank;
    const float *bias = lat_sq + (long)d * 256 * rank;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = malloc(sizeof(float) * C);
    float *lat_acc = malloc(sizeof(float) * rank);
    float *lat_sq_acc = malloc(sizeof(float) * rank);

    for (long i = 0; i < N; i++) {
        uint32_t klen; const unsigned char *xi = next_rec(x, nx, &pos, &klen);
        if ((int)klen != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, klen, d); return 3; }

        for (int c = 0; c < C; c++) s[c] = bias[c];
        for (int r = 0; r < rank; r++) { lat_acc[r] = 0.0f; lat_sq_acc[r] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *l = lin + ((long)j * 256 + v) * C;
            for (int c = 0; c < C; c++) s[c] += l[c];
            const float *ls = lat_sum + ((long)j * 256 + v) * rank;
            const float *lq = lat_sq + ((long)j * 256 + v) * rank;
            for (int r = 0; r < rank; r++) {
                lat_acc[r] += ls[r];
                lat_sq_acc[r] += lq[r];
            }
        }
        for (int r = 0; r < rank; r++) {
            float inter = 0.5f * (lat_acc[r] * lat_acc[r] - lat_sq_acc[r]);
            for (int c = 0; c < C; c++) s[c] += inter;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```