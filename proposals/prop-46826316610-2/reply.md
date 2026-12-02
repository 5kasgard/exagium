```hypothesis
Factorization Machine (FM) with class-specific embeddings captures pairwise feature interactions
at low rank (K=8), which are crucial for Adult (e.g., education × occupation). It adds only
~60k parameters over linear, so inference stays fast. If dev accuracy ≤ 0.8524 or ns/item > 2×
label-linear, the family fails its goal.
```

```python
"""Factorization Machine family for fixed-size byte items (tabular).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D4C31, d, K, C; float32 bias[C], linear[C][d][256], embed[C][d][256][K]."""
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
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # parameters per class
    bias = np.zeros(C, np.float32)
    linear = np.zeros((C, d, 256), np.float32)
    embed = (rng.normal(0, 1.0 / math.sqrt(K), (C, d, 256, K))).astype(np.float32)

    # Adam state
    mb = np.zeros_like(bias); vb = np.zeros_like(bias)
    ml = np.zeros_like(linear); vl = np.zeros_like(linear)
    me = np.zeros_like(embed); ve = np.zeros_like(embed)

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward
            scores = np.zeros((bsz, C), np.float32)
            sum_emb = np.zeros((bsz, C, K), np.float32)
            sum_sq = np.zeros((bsz, C, K), np.float32)
            for c in range(C):
                scores[:, c] = bias[c]
                for f in range(d):
                    v = xb[:, f]
                    scores[:, c] += linear[c, f, v]
                    e = embed[c, f, v]          # (bsz, K)
                    sum_emb[:, c] += e
                    sum_sq[:, c] += e * e
            inter = 0.5 * np.sum(sum_emb * sum_emb - sum_sq, axis=2)   # (bsz, C)
            scores += inter

            # softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            probs /= bsz                                      # (bsz, C)

            # gradients
            g_bias = probs.sum(axis=0)                        # (C,)
            g_linear = np.zeros_like(linear)
            g_embed = np.zeros_like(embed)

            for c in range(C):
                pc = probs[:, c]                              # (bsz,)
                g_bias[c] = pc.sum()
                for f in range(d):
                    v = xb[:, f]
                    np.add.at(g_linear[c, f], v, pc)          # (256,)
                    # embedding gradient: pc[i] * (sum_emb[i,c] - embed[c,f,v[i]])
                    diff = sum_emb[:, c] - embed[c, f, v]     # (bsz, K)
                    for k in range(K):
                        np.add.at(g_embed[c, f, :, k], v, pc * diff[:, k])

            # L2 regularization on linear and embed
            g_linear += L2 * linear
            g_embed += L2 * embed

            t += 1
            beta1, beta2 = 0.9, 0.999
            # update bias
            mb = beta1 * mb + (1 - beta1) * g_bias
            vb = beta2 * vb + (1 - beta2) * g_bias * g_bias
            bias -= LR * (mb / (1 - beta1 ** t)) / (np.sqrt(vb / (1 - beta2 ** t)) + 1e-8)
            # update linear
            ml = beta1 * ml + (1 - beta1) * g_linear
            vl = beta2 * vl + (1 - beta2) * g_linear * g_linear
            linear -= LR * (ml / (1 - beta1 ** t)) / (np.sqrt(vl / (1 - beta2 ** t)) + 1e-8)
            # update embed
            me = beta1 * me + (1 - beta1) * g_embed
            ve = beta2 * ve + (1 - beta2) * g_embed * g_embed
            embed -= LR * (me / (1 - beta1 ** t)) / (np.sqrt(ve / (1 - beta2 ** t)) + 1e-8)

    # write weights
    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 256 || d < 1 || d > 256) {
        fprintf(stderr, "bad dims\n"); return 3;
    }
    long expected = 16L + 4L * C + 4L * C * d * 256 + 4L * C * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *embed = linear + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_emb = malloc(sizeof(float) * C * K);
    float *sum_sq  = malloc(sizeof(float) * C * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            scores[c] = bias[c];
            for (int kk = 0; kk < K; kk++) {
                sum_emb[c * K + kk] = 0.0f;
                sum_sq[c * K + kk] = 0.0f;
            }
        }

        for (int f = 0; f < d; f++) {
            unsigned char v = xi[f];
            for (int c = 0; c < C; c++) {
                scores[c] += linear[((long)c * d + f) * 256 + v];
                const float *e = embed + (((long)c * d + f) * 256 + v) * K;
                for (int kk = 0; kk < K; kk++) {
                    float val = e[kk];
                    sum_emb[c * K + kk] += val;
                    sum_sq[c * K + kk] += val * val;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int kk = 0; kk < K; kk++) {
                float s = sum_emb[c * K + kk];
                inter += 0.5f * (s * s - sum_sq[c * K + kk]);
            }
            scores[c] += inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```