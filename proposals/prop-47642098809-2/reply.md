```hypothesis
Factorization Machine (FM) with rank 8 captures pairwise feature interactions efficiently.
Tabular data like Adult often benefits from cross-feature interactions (e.g., education × occupation).
With 14 fields × 256 values × rank 8, the model has ~32k parameters, similar to label-mlp16 but
with structured interactions. If dev accuracy does not exceed label-linear (0.8524), it suggests
the interactions are not predictive or rank 8 is too small.
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Each of 14 byte fields treated as categorical (256 values).
FM: w0 + sum_j w_{j,x_j} + 0.5 * ( (sum_j v_{j,x_j})^2 - sum_j v_{j,x_j}^2 ).
Binary cross-entropy, Adam lr=3e-3, L2=1e-4, minibatch 64, epochs min(100, ceil(600000/n)).
Weights: int32 magic 0x464D3130, d, k, C; float32 w0, w[d*256], v[d*256*k]."""
import json, math, struct, sys

import numpy as np

RANK = 8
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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float32)  # 0 or 1
    d = X.shape[1]
    k = RANK
    rng = np.random.default_rng(SEED)

    # Parameters
    w0 = np.array(0.0, dtype=np.float32)
    w = np.zeros(d * 256, dtype=np.float32)
    v = (rng.normal(0, 0.01, size=(d * 256, k))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_v, v_v = np.zeros_like(v), np.zeros_like(v)
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    idx = np.arange(n)
    for _ in range(epochs):
        rng.shuffle(idx)
        for s in range(0, n, BATCH):
            batch_idx = idx[s:s + BATCH]
            xb = X[batch_idx]
            yb = y[batch_idx]
            b = len(yb)

            # Forward
            # Linear part
            lin = w0 + np.sum(w[xb.reshape(-1)].reshape(b, d), axis=1)
            # Interaction part
            v_sum = np.sum(v[xb.reshape(-1)].reshape(b, d, k), axis=1)  # (b, k)
            v_sq_sum = np.sum(v[xb.reshape(-1)].reshape(b, d, k) ** 2, axis=1)  # (b, k)
            inter = 0.5 * np.sum(v_sum ** 2 - v_sq_sum, axis=1)
            logits = lin + inter

            # Logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = p - yb  # (b,)

            # Gradients
            # w0
            gw0 = grad.mean() + L2 * w0
            # w
            gw = np.zeros_like(w)
            np.add.at(gw, xb.reshape(-1), grad.repeat(d))
            gw /= b
            gw += L2 * w
            # v
            gv = np.zeros_like(v)
            # For each sample, each field, each factor: grad * (v_sum[f] - v[j,val,f])
            # Vectorized:
            v_sum_exp = v_sum[:, None, :]  # (b,1,k)
            xb_flat = xb.reshape(-1)  # (b*d,)
            grad_exp = grad[:, None, None]  # (b,1,1)
            v_sel = v[xb_flat].reshape(b, d, k)  # (b,d,k)
            diff = v_sum_exp - v_sel  # (b,d,k)
            gv_acc = grad_exp * diff  # (b,d,k)
            np.add.at(gv, xb_flat, gv_acc.reshape(-1, k))
            gv /= b
            gv += L2 * v

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * (gw0 * gw0)
            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * (gw * gw)
            m_v = beta1 * m_v + (1 - beta1) * gv
            v_v = beta2 * v_v + (1 - beta2) * (gv * gv)

            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            m_v_hat = m_v / (1 - beta1 ** t)
            v_v_hat = v_v / (1 - beta2 ** t)

            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + eps)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + eps)
            v -= LR * m_v_hat / (np.sqrt(v_v_hat) + eps)

    # Write weights
    magic = 0x464D3130  # 'FM10'
    out = struct.pack("<4i", magic, d, k, 2)
    out += w0.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: 14 bytes per record. Output: one byte class (0 or 1). */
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
    int d = hd[1], k = hd[2], C = hd[3];
    if (d != 14 || k != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16L + 4L + 4L * (long)d * 256 + 4L * (long)d * 256 * k;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;
    const float *v = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *v_sum = malloc(sizeof(float) * k);
    float *v_sq_sum = malloc(sizeof(float) * k);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        float lin = w0;
        for (int f = 0; f < k; f++) { v_sum[f] = 0.0f; v_sq_sum[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            int idx = j * 256 + xi[j];
            lin += w[idx];
            const float *vj = v + (long)idx * k;
            for (int f = 0; f < k; f++) {
                float val = vj[f];
                v_sum[f] += val;
                v_sq_sum[f] += val * val;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < k; f++) {
            inter += v_sum[f] * v_sum[f] - v_sq_sum[f];
        }
        inter *= 0.5f;
        float score = lin + inter;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```