```hypothesis
Family: factorization-machine (FM) with embedding size K=8.
Why: Adult income classification benefits from feature interactions (e.g., education × occupation). FM captures all pairwise interactions via low-rank embeddings, adding only O(d*K) parameters and O(d*K) inference cost. It should exceed label-linear (0.8524) and approach label-gbdt (0.8664) while being much faster than GBT.
Failure: If dev accuracy ≤ 0.8524 or inference cost exceeds label-linear by >2x, the hypothesis is disproved.
```

```python
import json, math, struct, sys

import numpy as np

K = 8
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 256
EPOCHS = 20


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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float32)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    bias = np.array([0.0], dtype=np.float32)
    linear = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    embed = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)
    m_bias = np.zeros_like(bias); v_bias = np.zeros_like(bias)
    m_linear = np.zeros_like(linear); v_linear = np.zeros_like(linear)
    m_embed = np.zeros_like(embed); v_embed = np.zeros_like(embed)
    t = 0
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            b = xb.shape[0]
            lin = bias + np.sum(linear[np.arange(d), xb.T], axis=0)
            emb = embed[np.arange(d), xb.T].transpose(1, 0, 2)
            sum_emb = np.sum(emb, axis=1)
            sum_sq = np.sum(emb * emb, axis=1)
            inter = 0.5 * np.sum(sum_emb * sum_emb - sum_sq, axis=1)
            score = lin + inter
            p = 1.0 / (1.0 + np.exp(-score))
            dp = (p - yb) / b
            d_score = dp
            d_bias = np.sum(d_score)
            d_linear = np.zeros_like(linear)
            for j in range(d):
                vals = xb[:, j]
                np.add.at(d_linear[j], vals, d_score)
            d_embed = np.zeros_like(embed)
            for j in range(d):
                vals = xb[:, j]
                for kk in range(K):
                    grad = d_score * (sum_emb[:, kk] - emb[:, j, kk])
                    np.add.at(d_embed[j, :, kk], vals, grad)
            d_bias += L2 * bias
            d_linear += L2 * linear
            d_embed += L2 * embed
            t += 1
            m_bias = beta1 * m_bias + (1 - beta1) * d_bias
            v_bias = beta2 * v_bias + (1 - beta2) * d_bias * d_bias
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)
            m_linear = beta1 * m_linear + (1 - beta1) * d_linear
            v_linear = beta2 * v_linear + (1 - beta2) * d_linear * d_linear
            m_hat = m_linear / (1 - beta1 ** t)
            v_hat = v_linear / (1 - beta2 ** t)
            linear -= LR * m_hat / (np.sqrt(v_hat) + eps)
            m_embed = beta1 * m_embed + (1 - beta1) * d_embed
            v_embed = beta2 * v_embed + (1 - beta2) * d_embed * d_embed
            m_hat = m_embed / (1 - beta1 ** t)
            v_hat = v_embed / (1 - beta2 ** t)
            embed -= LR * m_hat / (np.sqrt(v_hat) + eps)
    magic = 0x464D0001
    out = struct.pack("<4i", magic, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K <= 0) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 16 + 4L * (1 + d * 256 + d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + 1;
    const float *embed = linear + d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float score = bias[0];
        for (int j = 0; j < d; j++) {
            score += linear[j * 256 + xi[j]];
        }
        for (int kk = 0; kk < K; kk++) {
            float sum_emb = 0.0f;
            float sum_sq = 0.0f;
            for (int j = 0; j < d; j++) {
                float val = embed[(j * 256 + xi[j]) * K + kk];
                sum_emb += val;
                sum_sq += val * val;
            }
            score += 0.5f * (sum_emb * sum_emb - sum_sq);
        }
        unsigned char best = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```