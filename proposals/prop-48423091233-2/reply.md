```hypothesis
Factorization Machine (FM) with low-rank pairwise interactions (k=4) on per-value embeddings.
Adult has strong feature interactions (e.g., education × occupation); FM captures these with O(d·k) inference cost.
If dev accuracy ≤ 0.8524 (linear) or Ir/item > 2000, the model does not justify its complexity.
```

```python
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    linear = (rng.normal(0, 0.01, (d, 256))).astype(np.float32)
    factor = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    bias = np.float32(0.0)

    m_lin = np.zeros_like(linear)
    v_lin = np.zeros_like(linear)
    m_fac = np.zeros_like(factor)
    v_fac = np.zeros_like(factor)
    m_bias = np.float32(0.0)
    v_bias = np.float32(0.0)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]
            yy = y[idx]

            lin_term = bias + np.sum(linear[np.arange(d), x.T], axis=0)
            fact_sum = np.sum(factor[np.arange(d), x.T, :], axis=0)
            fact_sq_sum = np.sum(factor[np.arange(d), x.T, :] ** 2, axis=0)
            inter = 0.5 * np.sum(fact_sum ** 2 - fact_sq_sum, axis=1)
            logits = lin_term + inter

            sig = 1.0 / (1.0 + np.exp(-logits))
            dlogits = (sig - yy).astype(np.float32)

            dbias = np.sum(dlogits)
            dlinear = np.zeros_like(linear)
            for j in range(d):
                np.add.at(dlinear[j], x[:, j], dlogits)

            dfactor = np.zeros_like(factor)
            for j in range(d):
                vals = x[:, j]
                for l in range(K):
                    diff = fact_sum[:, l] - factor[j, vals, l]
                    grad = dlogits * diff
                    np.add.at(dfactor[j, :, l], vals, grad)

            dlinear += L2 * linear
            dfactor += L2 * factor

            t += 1
            m_lin = 0.9 * m_lin + 0.1 * dlinear
            v_lin = 0.999 * v_lin + 0.001 * dlinear * dlinear
            linear -= LR * (m_lin / (1 - 0.9 ** t)) / (np.sqrt(v_lin / (1 - 0.999 ** t)) + 1e-8)

            m_fac = 0.9 * m_fac + 0.1 * dfactor
            v_fac = 0.999 * v_fac + 0.001 * dfactor * dfactor
            factor -= LR * (m_fac / (1 - 0.9 ** t)) / (np.sqrt(v_fac / (1 - 0.999 ** t)) + 1e-8)

            m_bias = 0.9 * m_bias + 0.1 * dbias
            v_bias = 0.999 * v_bias + 0.001 * dbias * dbias
            bias -= LR * (m_bias / (1 - 0.9 ** t)) / (np.sqrt(v_bias / (1 - 0.999 ** t)) + 1e-8)

    magic = 0x464D3132
    out = struct.pack("<3I", magic, d, K)
    out += linear.astype("<f4").tobytes()
    out += factor.astype("<f4").tobytes()
    out += struct.pack("<f", bias)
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    uint32_t magic = hd[0];
    int d = hd[1];
    int K = hd[2];
    if (magic != 0x464D3132) { fprintf(stderr, "bad magic\n"); return 3; }
    if (d != 14) { fprintf(stderr, "unexpected d=%d\n", d); return 3; }
    if (K < 1 || K > 16) { fprintf(stderr, "bad K=%d\n", K); return 3; }
    size_t expected = 12 + (size_t)d * 256 * (1 + K) * sizeof(float) + sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld, expected %zu\n", nw, expected); return 3; }

    float *linear = (float *)(wb + 12);
    float *factor = linear + (size_t)d * 256;
    float bias = factor[(size_t)d * 256 * K];

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin_term = bias;
        float fact_sum[16];
        float fact_sq_sum[16];
        for (int l = 0; l < K; l++) {
            fact_sum[l] = 0.0f;
            fact_sq_sum[l] = 0.0f;
        }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            size_t idx = (size_t)j * 256 + v;
            lin_term += linear[idx];
            float *fptr = factor + (size_t)idx * K;
            for (int l = 0; l < K; l++) {
                float f = fptr[l];
                fact_sum[l] += f;
                fact_sq_sum[l] += f * f;
            }
        }

        float inter = 0.0f;
        for (int l = 0; l < K; l++) {
            inter += fact_sum[l] * fact_sum[l] - fact_sq_sum[l];
        }
        inter *= 0.5f;

        float logit = lin_term + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```