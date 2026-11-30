```hypothesis
Family: label-fm (Factorization Machine with rank-4 embeddings on the 14 raw fields).
Why: The Adult dataset has strong pairwise feature interactions (e.g., education × occupation) that a linear model misses. A rank-4 FM adds only ~14K parameters, trains in seconds, and computes interactions in O(d·k) at inference, keeping cost near label-linear.
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or inference cost exceeds 2× label-linear, the FM is not pulling its weight here.
```

```python
import json, math, struct, sys

import numpy as np

K = 4
LR = 0.01
L2 = 1e-4
BATCH = 256
EPOCHS = 50
SEED = 1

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
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    W = np.zeros((d, 256), dtype=np.float32)
    V = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mV, vV = np.zeros_like(V), np.zeros_like(V)
    t = 0
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]
            yb = y[idx]
            b = x.shape[0]

            linear = np.zeros(b, dtype=np.float32)
            for j in range(d):
                linear += W[j, x[:, j]]

            sum_v = np.zeros((b, K), dtype=np.float32)
            sum_v2 = np.zeros((b, K), dtype=np.float32)
            for j in range(d):
                vj = V[j, x[:, j]]
                sum_v += vj
                sum_v2 += vj * vj
            inter = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)

            logit = linear + inter
            p = 1.0 / (1.0 + np.exp(-logit))
            dlogit = (p - yb).astype(np.float32)

            grad_W = np.zeros_like(W)
            grad_V = np.zeros_like(V)
            for j in range(d):
                xj = x[:, j]
                np.add.at(grad_W[j], xj, dlogit)
                vj = V[j, xj]
                dv = dlogit[:, None] * (sum_v - vj)
                np.add.at(grad_V[j], xj, dv)

            grad_W += L2 * W
            grad_V += L2 * V

            t += 1
            mW = beta1 * mW + (1 - beta1) * grad_W
            vW = beta2 * vW + (1 - beta2) * grad_W * grad_W
            W -= LR * (mW / (1 - beta1 ** t)) / (np.sqrt(vW / (1 - beta2 ** t)) + eps)

            mV = beta1 * mV + (1 - beta1) * grad_V
            vV = beta2 * vV + (1 - beta2) * grad_V * grad_V
            V -= LR * (mV / (1 - beta1 ** t)) / (np.sqrt(vV / (1 - beta2 ** t)) + eps)

    magic = 0x464D3130
    out = struct.pack("<4i", magic, d, K, C)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K < 1 || K > 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W = (const float *)(hd + 4);
    const float *V = W + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_v[16];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = 0.0f;
        for (int kk = 0; kk < K; kk++) sum_v[kk] = 0.0f;
        float sum_v2[16] = {0};

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            linear += W[(long)j * 256 + v];
            const float *vj = V + ((long)j * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) {
                float val = vj[kk];
                sum_v[kk] += val;
                sum_v2[kk] += val * val;
            }
        }
        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) inter += sum_v[kk] * sum_v[kk] - sum_v2[kk];
        inter *= 0.5f;
        float logit1 = linear + inter;
        unsigned char best = (logit1 > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```