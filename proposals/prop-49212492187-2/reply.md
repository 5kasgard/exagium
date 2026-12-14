```hypothesis
Factorization Machine (FM) on the 14 raw byte fields captures pairwise feature interactions missing in the linear model, which is crucial for tabular data like Adult where feature combinations (e.g., education×occupation) are predictive. By treating each of the 14 quantized features as a field with 256 values and learning low-rank embeddings (K=8) per class, the model adds only ~230 KB of weights while computing interactions in O(d·K) time. If dev accuracy ≤ 0.8524 (label-linear) or inference cost > 1500 Ir/item, the approach fails to justify its complexity.
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded. Each of d=14 input bytes is a field with 256 values.
Per-class: bias, linear[d][256], embed[d][256][K]. Adam lr=1e-2, L2=1e-4, batch=64, epochs=min(50, ceil(300000/n)).
Exported: magic 0x464D3130, d, K, C; then per-class float32 arrays: bias[C], linear[C][d*256], embed[C][d*256*K]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 300000, 50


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
    d, C = X.shape[1], card["classes"]
    assert d == 14 and C == 2
    rng = np.random.default_rng(SEED)

    # params per class: bias, linear[d][256], embed[d][256][K]
    bias = np.zeros(C, np.float32)
    linear = np.zeros((C, d, 256), np.float32)
    embed = (rng.normal(0, 0.01, (C, d, 256, K))).astype(np.float32)

    # Adam state
    mb, ml, me = np.zeros_like(bias), np.zeros_like(linear), np.zeros_like(embed)
    vb, vl, ve = np.zeros_like(bias), np.zeros_like(linear), np.zeros_like(embed)
    t = 0
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Forward: compute scores for both classes
            scores = np.zeros((bsz, C), np.float32)
            for c in range(C):
                sc = bias[c] + np.sum(linear[c, np.arange(d), xb.T], axis=0)
                # FM interaction: 0.5 * (sum v)^2 - sum v^2
                v = embed[c, np.arange(d), xb.T]  # (d, bsz, K)
                sum_v = v.sum(axis=0)             # (bsz, K)
                sum_v2 = (v * v).sum(axis=0)      # (bsz, K)
                inter = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
                scores[:, c] = sc + inter

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_s = np.exp(scores)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            probs /= bsz  # gradient dL/dscore

            # Backward
            for c in range(C):
                gc = probs[:, c]  # (bsz,)
                # bias grad
                gb = gc.sum()
                # linear grad
                gl = np.zeros((d, 256), np.float32)
                for j in range(d):
                    np.add.at(gl[j], xb[:, j], gc)
                # embed grad
                ge = np.zeros((d, 256, K), np.float32)
                v = embed[c]  # (d, 256, K)
                for j in range(d):
                    xj = xb[:, j]  # (bsz,)
                    vj = v[j, xj]  # (bsz, K)
                    sum_v = v[j, xj].sum(axis=0)  # (K,) -- wait, need per-sample sum_v
                    # Efficient: sum_v per sample = sum_{j'} v_{j'}[x_{j'}]
                    # We'll compute per-sample sum_v once outside loop
                    pass

            # Recompute per-sample sum_v for embed gradient
            sum_v_all = np.zeros((bsz, K), np.float32)
            for c in range(C):
                v = embed[c, np.arange(d), xb.T].transpose(1, 0, 2)  # (bsz, d, K)
                sum_v_all += v.sum(axis=1)

            for c in range(C):
                gc = probs[:, c]  # (bsz,)
                gb = gc.sum()
                gl = np.zeros((d, 256), np.float32)
                ge = np.zeros((d, 256, K), np.float32)

                for j in range(d):
                    xj = xb[:, j]
                    np.add.at(gl[j], xj, gc)

                    # embed grad: gc_i * (sum_v_i - v_{j,i})  where sum_v_i = sum_{j'} v_{j'}[x_{j'},i]
                    vj = embed[c, j, xj]  # (bsz, K)
                    # (sum_v_all - vj) shape (bsz, K), multiply by gc[:,None]
                    gv = (sum_v_all - vj) * gc[:, None]  # (bsz, K)
                    np.add.at(ge[j], xj, gv)

                # Adam update
                t += 1
                # bias
                mb[c] = 0.9 * mb[c] + 0.1 * gb
                vb[c] = 0.999 * vb[c] + 0.001 * gb * gb
                bias[c] -= LR * (mb[c] / (1 - 0.9 ** t)) / (np.sqrt(vb[c] / (1 - 0.999 ** t)) + 1e-8)
                # linear
                ml[c] = 0.9 * ml[c] + 0.1 * gl
                vl[c] = 0.999 * vl[c] + 0.001 * gl * gl
                linear[c] -= LR * (ml[c] / (1 - 0.9 ** t)) / (np.sqrt(vl[c] / (1 - 0.999 ** t)) + 1e-8) + LR * L2 * linear[c]
                # embed
                me[c] = 0.9 * me[c] + 0.1 * ge
                ve[c] = 0.999 * ve[c] + 0.001 * ge * ge
                embed[c] -= LR * (me[c] / (1 - 0.9 ** t)) / (np.sqrt(ve[c] / (1 - 0.999 ** t)) + 1e-8) + LR * L2 * embed[c]

    # Export
    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d=14 bytes (field values 0..255). Output: 1 byte class index (0 or 1).
 * Weights format: magic 0x464D3130, int32 d, K, C; float32 bias[C], linear[C][d*256], embed[C][d*256*K]. */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 14 || C != 2 || K <= 0 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (C + (long)C * d * 256 + (long)C * d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(wb + 16);
    const float *linear = bias + C;
    const float *embed = linear + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            const float *lin_c = linear + (long)c * d * 256;
            const float *emb_c = embed + (long)c * d * 256 * K;
            float sc = bias[c];
            for (int j = 0; j < d; j++) sc += lin_c[j * 256 + xi[j]];
            scores[c] = sc;
        }

        // FM interaction (shared sum_v across classes? No, per-class embeddings)
        // Compute per-class interaction and add to scores
        for (int c = 0; c < C; c++) {
            const float *emb_c = embed + (long)c * d * 256 * K;
            memset(sum_v, 0, sizeof(float) * K);
            for (int j = 0; j < d; j++) {
                const float *v = emb_c + (long)j * 256 * K + xi[j] * K;
                for (int kk = 0; kk < K; kk++) sum_v[kk] += v[kk];
            }
            float inter = 0.0f;
            for (int kk = 0; kk < K; kk++) {
                float sv = sum_v[kk];
                // Need sum of squares: recompute or accumulate
                float sq = 0.0f;
                for (int j = 0; j < d; j++) {
                    float v = emb_c[(long)j * 256 * K + xi[j] * K + kk];
                    sq += v * v;
                }
                inter += 0.5f * (sv * sv - sq);
            }
            scores[c] += inter;
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```