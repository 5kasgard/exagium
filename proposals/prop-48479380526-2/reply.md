```hypothesis
Factorization Machine (FM) with low-rank pairwise interactions captures feature crosses missed by linear models
while staying extremely compact and fast: each of the 14 columns has 256 quantized values; we learn a linear
weight and a K-dim factor vector per (column, value, class). Inference sums 14 vectors per class and computes
pairwise interactions via the FM identity in O(d*K + K) time. With K=2 and C=2 this adds only ~86 KiB and a few
hundred FLOPs/item, well below label-linear's cost, and should exceed its 0.8524 accuracy by modeling interactions
like education×occupation. Failure would be dev accuracy ≤ 0.8524 or Ir/item > 1000.
```

```python
import json, math, struct, sys

import numpy as np

K = 2
SEED, LR, L2, BATCH, EPOCHS = 1, 0.02, 1e-4, 256, 12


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

    # params: bias[C], w[d,256,C], v[d,256,K,C]
    bias = np.zeros(C, np.float32)
    w = (rng.normal(0, 0.01, (d, 256, C)) * 0.0).astype(np.float32)
    v = (rng.normal(0, 0.01, (d, 256, K, C)) * math.sqrt(1.0 / K)).astype(np.float32)

    n = X.shape[0]
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            m = xb.shape[0]

            # forward
            scores = np.tile(bias, (m, 1))
            sum_v = np.zeros((m, K, C), np.float32)
            sum_v2 = np.zeros((m, K, C), np.float32)
            for j in range(d):
                vals = xb[:, j]
                scores += w[j, vals]  # (m, C)
                sum_v += v[j, vals]   # (m, K, C)
                sum_v2 += v[j, vals] ** 2
            inter = 0.5 * ((sum_v ** 2 - sum_v2).sum(axis=1))  # (m, C)
            scores += inter

            # softmax + cross-entropy grad
            scores -= scores.max(axis=1, keepdims=True)
            exp_s = np.exp(scores)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            probs[np.arange(m), yb] -= 1.0
            grad = probs / m  # (m, C)

            # backward
            dbias = grad.sum(axis=0)
            dw = np.zeros_like(w)
            dv = np.zeros_like(v)
            for j in range(d):
                vals = xb[:, j]
                for c in range(C):
                    dw[j, vals, c] += grad[:, c]
                # d(inter)/dv = v * (sum_v - v) for each factor
                # grad_inter = grad[:, c] * (sum_v[:, f, c] - v[j, vals, f, c])
                for c in range(C):
                    g = grad[:, c]  # (m,)
                    for f in range(K):
                        dv[j, vals, f, c] += g * (sum_v[:, f, c] - v[j, vals, f, c])

            # L2
            dw += L2 * w
            dv += L2 * v
            dbias += L2 * bias

            # update
            bias -= LR * dbias
            w -= LR * dw
            v -= LR * dv

    # pack: magic, d, K, C, then bias[C], w[d,256,C], v[d,256,K,C] all float32 LE
    magic = 0x464D3100  # "FM1\0"
    out = struct.pack("<4i", magic, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 8) { fprintf(stderr, "bad params\n"); return 3; }

    size_t need = 16;
    need += (size_t)C * 4;
    need += (size_t)d * 256 * C * 4;
    need += (size_t)d * 256 * K * C * 4;
    if (nw != (long)need) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, need); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *bias = p; p += C;
    const float *w = p;  p += (size_t)d * 256 * C;
    const float *v = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = calloc((size_t)K * C, sizeof(float));
    float *sum_v2 = calloc((size_t)K * C, sizeof(float));
    float *scores = malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];
        memset(sum_v, 0, (size_t)K * C * sizeof(float));
        memset(sum_v2, 0, (size_t)K * C * sizeof(float));

        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            size_t base_w = ((size_t)j * 256 + val) * C;
            size_t base_v = ((size_t)j * 256 + val) * K * C;
            for (int c = 0; c < C; c++) {
                scores[c] += w[base_w + c];
                for (int f = 0; f < K; f++) {
                    float vj = v[base_v + (size_t)f * C + c];
                    sum_v[f * C + c] += vj;
                    sum_v2[f * C + c] += vj * vj;
                }
            }
        }
        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int f = 0; f < K; f++) {
                float sv = sum_v[f * C + c];
                inter += 0.5f * (sv * sv - sum_v2[f * C + c]);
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