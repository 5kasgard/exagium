```hypothesis
We propose a field-aware factorization machine (FM) with latent dimension k=4, treating each of the 14 byte columns as a categorical field with 256 possible values. This captures pairwise feature interactions with low rank, which should improve over linear models on tabular data with mixed ordinal/categorical features. The model is trained with Adam on binary cross-entropy. If dev accuracy does not exceed 0.8524 (label-linear) or if inference cost exceeds label-mlp16 (~2300 Ir/item), the hypothesis fails.
```

```python
"""Field-aware Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: each of the 14 input bytes is a field with 256 values (ordinal = quantile bins, categorical = category index).
Model: w0 + sum_i w[i, x_i] + 0.5 * ( (sum_i v[i, x_i])^2 - sum_i v[i, x_i]^2 )
Exported as: int32 magic 0x464D3130, d, k, C; float32 w0, w[d][256], v[d][256][k] (all little-endian)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
K = 4  # latent dimension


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

    # parameters
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    v = np.zeros((d, 256, K), dtype=np.float32)

    # Adam state
    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    m_w = np.zeros_like(w)
    v_w = np.zeros_like(w)
    m_v = np.zeros_like(v)
    v_v = np.zeros_like(v)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb = X[idx]
            yb = y[idx]
            bs = len(yb)

            # forward
            linear = w0 + np.sum(w[np.arange(d)[:, None], Xb.T], axis=0)  # (bs,)
            sum_v = np.sum(v[np.arange(d)[:, None], Xb.T], axis=0)        # (bs, K)
            sum_v2 = np.sum(v[np.arange(d)[:, None], Xb.T] ** 2, axis=0)  # (bs, K)
            interaction = 0.5 * np.sum(sum_v ** 2 - sum_v2, axis=1)
            logit = linear + interaction
            p = 1.0 / (1.0 + np.exp(-logit))
            # gradient of binary cross-entropy w.r.t logit
            dlogit = (p - yb).astype(np.float32)  # (bs,)

            # gradients
            gw0 = np.mean(dlogit)
            gw = np.zeros_like(w)
            gv = np.zeros_like(v)

            # vectorized gradient accumulation
            for i in range(d):
                xi = Xb[:, i]  # (bs,)
                # linear weight gradient
                np.add.at(gw[i], xi, dlogit)
                # latent vector gradient
                # dlogit * (sum_v - v[i, xi]) for each factor
                diff = sum_v - v[i, xi]  # (bs, K)
                # multiply by dlogit[:, None]
                grad_v = dlogit[:, None] * diff  # (bs, K)
                np.add.at(gv[i], xi, grad_v)

            # L2 regularization
            gw += L2 * w
            gv += L2 * v

            # Adam update
            t += 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            m_hat = m_w0 / (1 - beta1 ** t)
            v_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # w
            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * gw * gw
            m_hat = m_w / (1 - beta1 ** t)
            v_hat = v_w / (1 - beta2 ** t)
            w -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # v
            m_v = beta1 * m_v + (1 - beta1) * gv
            v_v = beta2 * v_v + (1 - beta2) * gv * gv
            m_hat = m_v / (1 - beta1 ** t)
            v_hat = v_v / (1 - beta2 ** t)
            v -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # write weights.bin
    # magic, d, k, C
    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += np.array([w0], dtype="<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Field-aware Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (one per field). Output: one byte class index (0 or 1).
 * Weights format: int32 magic=0x464D3130, d, k, C; float32 w0, w[d][256], v[d][256][k]. */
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
    if (C != 2 || d < 1 || K < 1 || K > 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *v = w + d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_v[16], sum_v2[16];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = w0;
        for (int f = 0; f < K; f++) { sum_v[f] = 0.0f; sum_v2[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            linear += w[j * 256 + val];
            const float *vj = v + (j * 256 + val) * K;
            for (int f = 0; f < K; f++) {
                float vf = vj[f];
                sum_v[f] += vf;
                sum_v2[f] += vf * vf;
            }
        }

        float interaction = 0.0f;
        for (int f = 0; f < K; f++) interaction += sum_v[f] * sum_v[f] - sum_v2[f];
        interaction *= 0.5f;

        float logit = linear + interaction;
        unsigned char best = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```