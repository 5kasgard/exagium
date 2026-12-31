```hypothesis
Factorization Machine (FM) with k=8 embeddings captures pairwise feature interactions
efficiently, which is crucial for tabular data with mixed ordinal/categorical columns.
It adds only O(d*k) parameters (d=14, k=8) over a linear model, keeping inference fast.
If dev accuracy does not exceed label-linear (0.8524), interactions are not beneficial here.
```
```python
"""Factorization Machine for tabular label tasks: linear + pairwise dot products.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights: int32 magic 0x464D3132, d, k, C; float32 linear[d][256], emb[d][256][k], bias[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
K = 8  # embedding size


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
    rng = np.random.default_rng(SEED)

    # parameters: linear[d,256], emb[d,256,K], bias[C]
    linear = (rng.normal(0, 0.01, (d, 256))).astype(np.float32)
    emb = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    bias = np.zeros(C, np.float32)

    # Adam state
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # gather embeddings and linear weights for each feature
            # linear_part: (B,) = sum_j linear[j, xb[:,j]]
            lin_vals = linear[np.arange(d), xb.T].T  # (B, d)
            linear_part = lin_vals.sum(axis=1)       # (B,)

            # emb_vals: (B, d, K)
            emb_vals = emb[np.arange(d), xb.T].transpose(1, 0, 2)

            # FM interaction: 0.5 * ( (sum_v)^2 - sum(v^2) )
            sum_v = emb_vals.sum(axis=1)             # (B, K)
            sum_v2 = (emb_vals ** 2).sum(axis=1)     # (B, K)
            inter = 0.5 * ((sum_v ** 2 - sum_v2).sum(axis=1))  # (B,)

            logits = linear_part + inter + bias[1]   # bias[0] is 0, bias[1] learned
            # binary cross-entropy gradient w.r.t logits (sigmoid)
            p = 1.0 / (1.0 + np.exp(-logits))
            grad_logit = (p - yb).astype(np.float32)  # (B,)

            # gradients
            # linear gradient: for each feature j, add grad_logit to linear[j, xb[:,j]]
            grad_lin = np.zeros_like(linear)
            for j in range(d):
                np.add.at(grad_lin[j], xb[:, j], grad_logit)
            grad_lin /= B
            grad_lin += L2 * linear

            # emb gradient: for each feature j, grad_logit[:,None] * (sum_v - emb_vals[:,j,:])
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                # (B, K) * (B, K) -> (B, K)
                g = grad_logit[:, None] * (sum_v - emb_vals[:, j, :])
                np.add.at(grad_emb[j], xb[:, j], g)
            grad_emb /= B
            grad_emb += L2 * emb

            # bias gradient (only for class 1)
            grad_bias = np.zeros_like(bias)
            grad_bias[1] = grad_logit.mean()
            grad_bias += L2 * bias

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            for param, grad, m, v in [
                (linear, grad_lin, m_lin, v_lin),
                (emb, grad_emb, m_emb, v_emb),
                (bias, grad_bias, m_bias, v_bias),
            ]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # write weights
    magic = 0x464D3132  # 'FM12'
    out = struct.pack("<4i", magic, d, K, C)
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D3132) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K <= 0 || d <= 0 || d > 256) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 + (long)d * 256 * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *emb = linear + (long)d * 256;
    const float *bias = emb + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear_part = 0.0f;
        for (int j = 0; j < K; j++) { sum_v[j] = 0.0f; sum_v2[j] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            linear_part += linear[(long)j * 256 + v];
            const float *e = emb + ((long)j * 256 + v) * K;
            for (int u = 0; u < K; u++) {
                float val = e[u];
                sum_v[u] += val;
                sum_v2[u] += val * val;
            }
        }

        float inter = 0.0f;
        for (int u = 0; u < K; u++) inter += sum_v[u] * sum_v[u] - sum_v2[u];
        inter *= 0.5f;

        float logit = linear_part + inter + bias[1];  // bias[0] is 0
        float p = 1.0f / (1.0f + expf(-logit));
        unsigned char pred = (p > 0.5f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```