```hypothesis
Family: label-fm (Factorization Machine for categorical features).
Why: The Adult dataset has 14 categorical features (ordinal columns are quantile-binned). A factorization machine models all pairwise interactions via low-rank embeddings (k=8), capturing combinatorial effects that a linear model misses, while inference requires only 91 dot products of length 8 per item. This should beat label-linear's 0.8524 dev accuracy with modest CPU overhead.
Failure: If dev accuracy ≤ 0.8524 or inference cost exceeds label-linear by >2×.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D3130, d, k, C, bias, linear[d][256], embed[d][256][k] (all float32)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
K = 8  # embedding dimension, chosen on tuning split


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
    assert C == 2, "binary classification only"

    rng = np.random.default_rng(SEED)
    # parameters
    bias = np.float32(0.0)
    linear = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    embed = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    params = [bias, linear, embed]
    # Adam state: (m, v) for each parameter array
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(idx)

            # forward
            lin_part = np.zeros(B, np.float32)
            sum_v = np.zeros((B, K), np.float32)
            sum_v_sq = np.zeros((B, K), np.float32)
            for j in range(d):
                vals = xb[:, j]
                lin_part += linear[j, vals]
                v = embed[j, vals]          # (B, K)
                sum_v += v
                sum_v_sq += v * v
            inter = 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=1)
            logit = bias + lin_part + inter

            # loss gradient
            sig = 1.0 / (1.0 + np.exp(-logit))
            dlogit = (sig - yb).astype(np.float32)  # (B,)

            # gradients
            dbias = np.float32(dlogit.sum())
            dlinear = np.zeros_like(linear)
            dembed = np.zeros_like(embed)

            for j in range(d):
                vals = xb[:, j]
                # linear gradient
                np.add.at(dlinear[j], vals, dlogit)
                # embedding gradient
                v = embed[j, vals]          # (B, K)
                grad_v = dlogit[:, None] * (sum_v - v)  # (B, K)
                np.add.at(dembed[j], vals, grad_v)

            # L2 regularization
            dbias += 2 * L2 * bias
            dlinear += 2 * L2 * linear
            dembed += 2 * L2 * embed

            grads = [dbias, dlinear, dembed]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += np.array(bias, dtype="<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte per record (class 0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K <= 0 || d <= 0) { fprintf(stderr, "bad header values\n"); return 3; }
    long expected = 16L + 4L * (1L + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *linear = p + 1;
    const float *embed = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = bias;
        float sum_v[16];  // K <= 16
        float sum_v_sq[16];
        for (int l = 0; l < K; l++) { sum_v[l] = 0.0f; sum_v_sq[l] = 0.0f; }

        for (int j = 0; j < d; j++) {
            int val = xi[j];
            score += linear[(long)j * 256 + val];
            const float *v = embed + ((long)j * 256 + val) * K;
            for (int l = 0; l < K; l++) {
                float vv = v[l];
                sum_v[l] += vv;
                sum_v_sq[l] += vv * vv;
            }
        }
        for (int l = 0; l < K; l++) {
            score += 0.5f * (sum_v[l] * sum_v[l] - sum_v_sq[l]);
        }

        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```