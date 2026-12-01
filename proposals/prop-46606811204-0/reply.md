```hypothesis
Family: label-fm (factorization machine with 8-d embeddings per feature value).
Why: The 14 pre-binned features (ordinal quantiles + categorical indices) have strong pairwise interactions (e.g., education × occupation, capital-gain × hours). A linear model misses these; a full MLP is heavier. An FM adds only a low-rank interaction term (sum_v^2 - sum_v^2)/2, keeping weights ~130 KB and inference fast. Trained with Adam + logistic loss on the full 26k rows, it should lift accuracy above label-linear's 0.8524.
Failure signal: dev accuracy ≤ 0.855 (interactions not captured or overfitting).
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x464D4C31, d, K, C, bias, linear[d*256], embed[d*256*K] (all float32 little-endian)."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100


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
    C = card["classes"]
    assert C == 2, "FM binary only"
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # parameters
    bias = np.float32(0.0)
    linear = np.zeros((d, 256), dtype=np.float32)
    embed = (rng.normal(0, 1.0 / math.sqrt(K), (d, 256, K))).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward
            lin_part = bias + np.sum(linear[np.arange(d), xb.T], axis=0)  # (bsz,)
            sum_v = np.sum(embed[np.arange(d), xb.T], axis=0)               # (bsz, K)
            sum_v2 = np.sum(embed[np.arange(d), xb.T] ** 2, axis=0)         # (bsz, K)
            inter = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)            # (bsz,)
            score = lin_part + inter                                        # (bsz,)

            # gradient of logistic loss
            sig = 1.0 / (1.0 + np.exp(-score))
            grad = (sig - yb).astype(np.float32)                            # (bsz,)

            # backward
            dbias = np.sum(grad)
            # linear gradients: for each feature j, add grad to linear[j, xb[:,j]]
            dlin = np.zeros_like(linear)
            for j in range(d):
                np.add.at(dlin[j], xb[:, j], grad)
            # embedding gradients: for each feature j, add grad * (sum_v - embed[j, xb[:,j]])
            demb = np.zeros_like(embed)
            for j in range(d):
                diff = sum_v - embed[j, xb[:, j]]                           # (bsz, K)
                # grad[:, None] * diff  -> (bsz, K), accumulate into demb[j, xb[:,j]]
                np.add.at(demb[j], xb[:, j], grad[:, None] * diff)

            # L2 regularization
            dlin += L2 * linear
            demb += L2 * embed

            # Adam update
            t += 1
            # bias
            m_bias = 0.9 * m_bias + 0.1 * dbias
            v_bias = 0.999 * v_bias + 0.001 * dbias * dbias
            bias -= LR * (m_bias / (1 - 0.9 ** t)) / (np.sqrt(v_bias / (1 - 0.999 ** t)) + 1e-8)
            # linear
            m_lin = 0.9 * m_lin + 0.1 * dlin
            v_lin = 0.999 * v_lin + 0.001 * dlin * dlin
            linear -= LR * (m_lin / (1 - 0.9 ** t)) / (np.sqrt(v_lin / (1 - 0.999 ** t)) + 1e-8)
            # embed
            m_emb = 0.9 * m_emb + 0.1 * demb
            v_emb = 0.999 * v_emb + 0.001 * demb * demb
            embed -= LR * (m_emb / (1 - 0.9 ** t)) / (np.sqrt(v_emb / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    magic = 0x464D4C31  # 'FML1'
    header = struct.pack("<4i", magic, d, K, C)
    body = struct.pack("<f", bias) + linear.astype("<f4").tobytes() + embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: one byte class index (0 or 1).
 * Weights format: magic 0x464D4C31, int32 d, K, C; float32 bias; float32 linear[d*256]; float32 embed[d*256*K]. */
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
    if (C != 2 || K <= 0 || d <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *linear = p + 1;
    const float *embed = p + 1 + d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin_part = bias;
        for (int j = 0; j < K; j++) { sum_v[j] = 0.0f; sum_v2[j] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            lin_part += linear[j * 256 + v];
            const float *e = embed + (j * 256 + v) * K;
            for (int u = 0; u < K; u++) {
                float ev = e[u];
                sum_v[u] += ev;
                sum_v2[u] += ev * ev;
            }
        }
        float inter = 0.0f;
        for (int u = 0; u < K; u++) {
            float sv = sum_v[u];
            inter += 0.5f * (sv * sv - sum_v2[u]);
        }
        float score = lin_part + inter;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```