```hypothesis
Family: label-fm (factorization machine with K=4).  
Why: Adult has strong pairwise interactions (e.g., education × occupation, marital-status × relationship) that a linear model misses. A factorization machine captures all pairwise interactions via low-rank embeddings, adding only O(d·K) parameters and O(d·K) inference cost. With d=14, K=4 this is ~36k parameters — tiny and fast.  
Failure signal: dev accuracy ≤ 0.8524 (label-linear’s score) or inference cost ≥ label-linear’s 719 Ir/item.
```

```python
"""Factorization Machine (FM) for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D4C31, d, K, C; float32 bias[C], linear[C][d][256], embed[C][d][256][K]."""
import json, math, struct, sys

import numpy as np

K = 4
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
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # parameters
    bias = np.zeros(C, np.float32)
    linear = np.zeros((C, d, 256), np.float32)
    embed = (rng.normal(0, 0.01, (C, d, 256, K)) * math.sqrt(2.0 / K)).astype(np.float32)

    # Adam state
    mb, vb = np.zeros_like(bias), np.zeros_like(bias)
    ml, vl = np.zeros_like(linear), np.zeros_like(linear)
    me, ve = np.zeros_like(embed), np.zeros_like(embed)
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward
            scores = np.zeros((bsz, C), np.float32)
            V = np.zeros((C, bsz, K), np.float32)
            S = np.zeros((C, bsz), np.float32)
            for c in range(C):
                # linear part
                lin = bias[c].copy()
                for j in range(d):
                    lin += linear[c, j, xb[:, j]]
                # interaction part
                Vc = np.zeros((bsz, K), np.float32)
                Sc = np.zeros(bsz, np.float32)
                for j in range(d):
                    v = embed[c, j, xb[:, j]]
                    Vc += v
                    Sc += (v * v).sum(axis=1)
                inter = 0.5 * ((Vc * Vc).sum(axis=1) - Sc)
                scores[:, c] = lin + inter
                V[c] = Vc
                S[c] = Sc

            # softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            probs /= bsz  # dL/dscores

            # gradients
            g_bias = probs.sum(axis=0) + L2 * bias
            g_linear = np.zeros_like(linear)
            g_embed = np.zeros_like(embed)

            for c in range(C):
                dc = probs[:, c]  # (bsz,)
                # bias
                # linear
                for j in range(d):
                    vals = xb[:, j]
                    np.add.at(g_linear[c, j], vals, dc)
                g_linear[c] += L2 * linear[c]
                # embed
                for j in range(d):
                    vals = xb[:, j]
                    v = embed[c, j, vals]  # (bsz, K)
                    # dL/dv = dc * (V_c - v)
                    dv = dc[:, None] * (V[c] - v)
                    np.add.at(g_embed[c, j], vals, dv)
                g_embed[c] += L2 * embed[c]

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            # bias
            mb = beta1 * mb + (1 - beta1) * g_bias
            vb = beta2 * vb + (1 - beta2) * g_bias * g_bias
            mb_hat = mb / (1 - beta1 ** t)
            vb_hat = vb / (1 - beta2 ** t)
            bias -= LR * mb_hat / (np.sqrt(vb_hat) + eps)
            # linear
            ml = beta1 * ml + (1 - beta1) * g_linear
            vl = beta2 * vl + (1 - beta2) * g_linear * g_linear
            ml_hat = ml / (1 - beta1 ** t)
            vl_hat = vl / (1 - beta2 ** t)
            linear -= LR * ml_hat / (np.sqrt(vl_hat) + eps)
            # embed
            me = beta1 * me + (1 - beta1) * g_embed
            ve = beta2 * ve + (1 - beta2) * g_embed * g_embed
            me_hat = me / (1 - beta1 ** t)
            ve_hat = ve / (1 - beta2 ** t)
            embed -= LR * me_hat / (np.sqrt(ve_hat) + eps)

    # write weights.bin
    magic = 0x464D4C31  # "FML1"
    hdr = struct.pack("<4i", magic, d, K, C)
    payload = hdr
    payload += bias.astype("<f4").tobytes()
    payload += linear.astype("<f4").tobytes()
    payload += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(payload)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes (d=14 for adult); output is one byte class index. */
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
    if (C < 1 || C > 256 || K < 1 || K > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (C + (long)C * d * 256 + (long)C * d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *bias = p; p += C;
    const float *linear = p; p += (long)C * d * 256;
    const float *embed = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float best_score = -1e30f;
        unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            float score = bias[c];
            float V[16];  /* K <= 16 in practice; we only support K up to 16 */
            float S = 0.0f;
            for (int kk = 0; kk < K; kk++) V[kk] = 0.0f;

            for (int j = 0; j < d; j++) {
                int v = xi[j];
                score += linear[((long)c * d + j) * 256 + v];
                const float *e = embed + (((long)c * d + j) * 256 + v) * K;
                for (int kk = 0; kk < K; kk++) {
                    float ev = e[kk];
                    V[kk] += ev;
                    S += ev * ev;
                }
            }
            float V2 = 0.0f;
            for (int kk = 0; kk < K; kk++) V2 += V[kk] * V[kk];
            score += 0.5f * (V2 - S);

            if (score > best_score) {
                best_score = score;
                best_class = (unsigned char)c;
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```