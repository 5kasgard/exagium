```hypothesis
Family: label-fm (Factorization Machine on raw byte features).  
Why: The Adult task has 14 features (6 ordinal quantile-binned, 8 categorical) with known pairwise interactions (e.g., education×occupation, marital-status×relationship). A degree-2 FM with K=8 embeddings per (feature,value) pair captures all pairwise interactions in O(d·K) time, adding only ~1.3k parameters over linear. It should beat label-linear (0.8524) by modeling interactions without the cost of a full MLP.  
Failure signal: If dev accuracy ≤ 0.853 or Ir/item > 2500, the interaction gain doesn't justify the cost.
```

```python
import json, math, struct, sys

import numpy as np

MAGIC = 0x464D3130  # "FM10"
K = 8
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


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
    y_bytes = b"".join(records(sys.argv[3]))
    y = np.frombuffer(y_bytes, dtype=np.uint8).astype(np.int64)
    y = 2 * y - 1  # {-1, 1}

    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    bias = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    e = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    m_bias, v_bias = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_e, v_e = np.zeros_like(e), np.zeros_like(e)

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            bs = len(idx)

            db = 0.0
            dw = np.zeros_like(w)
            de = np.zeros_like(e)

            for i in range(bs):
                xi = xb[i]
                yi = yb[i]

                sum_e = e[np.arange(d), xi, :].sum(axis=0)

                w_sum = w[np.arange(d), xi].sum()
                inter = 0.0
                for j in range(d):
                    v = xi[j]
                    inter += np.dot(e[j, v], sum_e - e[j, v])
                score = bias + w_sum + 0.5 * inter

                sig = 1.0 / (1.0 + math.exp(yi * score))
                dL = -yi * sig

                db += dL
                for j in range(d):
                    v = xi[j]
                    dw[j, v] += dL
                    de[j, v] += dL * (sum_e - e[j, v])

            db /= bs
            dw /= bs
            de /= bs

            db += L2 * bias
            dw += L2 * w
            de += L2 * e

            t += 1
            m_bias = beta1 * m_bias + (1 - beta1) * db
            v_bias = beta2 * v_bias + (1 - beta2) * (db * db)
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (math.sqrt(v_hat) + eps)

            m_w = beta1 * m_w + (1 - beta1) * dw
            v_w = beta2 * v_w + (1 - beta2) * (dw * dw)
            m_hat_w = m_w / (1 - beta1 ** t)
            v_hat_w = v_w / (1 - beta2 ** t)
            w -= LR * m_hat_w / (np.sqrt(v_hat_w) + eps)

            m_e = beta1 * m_e + (1 - beta1) * de
            v_e = beta2 * v_e + (1 - beta2) * (de * de)
            m_hat_e = m_e / (1 - beta1 ** t)
            v_hat_e = v_e / (1 - beta2 ** t)
            e -= LR * m_hat_e / (np.sqrt(v_hat_e) + eps)

    out = struct.pack("<4i", MAGIC, d, K, 1)
    out += np.array([bias], dtype=np.float32).tobytes()
    out += w.astype("<f4").tobytes()
    out += e.astype("<f4").tobytes()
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
    if (d != 14 || C != 1) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *w = p + 1;
    const float *e = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_e = (float *)malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int f = 0; f < K; f++) sum_e[f] = 0.0f;
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            const float *ejv = e + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) sum_e[f] += ejv[f];
        }

        float score = bias;
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            score += w[j * 256 + v];
        }
        float inter = 0.0f;
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            const float *ejv = e + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                inter += ejv[f] * (sum_e[f] - ejv[f]);
            }
        }
        score += 0.5f * inter;

        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }

    free(sum_e);
    return 0;
}
```