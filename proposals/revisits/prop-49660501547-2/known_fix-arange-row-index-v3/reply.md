```hypothesis
Family: label-fm (Factorization Machine). Adult has 14 mixed-type features binned to 255 values; pairwise interactions matter but full one-hot is wide. FM learns a 16-d embedding per (feature, value) and computes interactions in O(d·K) via the (∑v)²−∑v² trick. Beats label-linear (0.8524) by capturing non-linearities at similar latency (≈1k flops/item). Fails if embeddings overfit rare categories or if interactions are negligible (then linear term dominates and matches label-linear).
```
```python
import json, math, struct, sys

import numpy as np

K = 16
SEED, LR, L2, BATCH, MAX_EPOCHS = 1, 1e-2, 1e-5, 256, 30


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 14 and C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    W = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    E = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)
    b = np.zeros((), dtype=np.float32)

    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mE, vE = np.zeros_like(E), np.zeros_like(E)
    mb, vb = np.zeros_like(b), np.zeros_like(b)

    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for _ in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = len(yb)

            lin = np.sum(W[np.arange(d), xb.T], axis=0)
            fm = np.zeros(bs, dtype=np.float32)
            for k in range(K):
                vals = E[:, :, k][np.arange(d), xb.T]
                sum_k = np.sum(vals, axis=0)
                sum_sq_k = np.sum(vals * vals, axis=0)
                fm += 0.5 * (sum_k * sum_k - sum_sq_k)
            logit = lin + fm + b

            p = 1.0 / (1.0 + np.exp(-logit))
            grad = p - yb

            gb = np.sum(grad)
            gW = np.zeros_like(W)
            for j in range(d):
                np.add.at(gW[j], xb[:, j], grad)

            gE = np.zeros_like(E)
            for k in range(K):
                ek = E[:, :, k]
                vals = ek[np.arange(d), xb.T]
                sum_k = np.sum(vals, axis=0)
                for j in range(d):
                    deriv = grad * (sum_k - vals[j])
                    np.add.at(gE[j, :, k], xb[:, j], deriv)

            gW += L2 * W
            gE += L2 * E
            gb += L2 * b

            t += 1
            mW = beta1 * mW + (1 - beta1) * gW
            vW = beta2 * vW + (1 - beta2) * gW * gW
            W -= LR * (mW / (1 - beta1 ** t)) / (np.sqrt(vW / (1 - beta2 ** t)) + eps)

            mE = beta1 * mE + (1 - beta1) * gE
            vE = beta2 * vE + (1 - beta2) * gE * gE
            E -= LR * (mE / (1 - beta1 ** t)) / (np.sqrt(vE / (1 - beta2 ** t)) + eps)

            mb = beta1 * mb + (1 - beta1) * gb
            vb = beta2 * vb + (1 - beta2) * gb * gb
            b -= LR * (mb / (1 - beta1 ** t)) / (np.sqrt(vb / (1 - beta2 ** t)) + eps)

    magic = 0x464D0001
    out = struct.pack("<4i", magic, d, K, C)
    out += W.astype("<f4").tobytes()
    out += E.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K <= 0 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 + (long)d * 256 * K + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W = (const float *)(hd + 4);
    const float *E = W + (long)d * 256;
    const float *b = E + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin = 0.0f;
        for (int j = 0; j < d; j++) lin += W[(long)j * 256 + xi[j]];

        float fm = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            float sum = 0.0f, sum_sq = 0.0f;
            for (int j = 0; j < d; j++) {
                float v = E[((long)j * 256 + xi[j]) * K + kk];
                sum += v;
                sum_sq += v * v;
            }
            fm += 0.5f * (sum * sum - sum_sq);
        }

        float logit = lin + fm + b[0];
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```