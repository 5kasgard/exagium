```hypothesis
Family: label-fm (Factorization Machine with per-value embeddings).
Why: Adult has 14 columns (6 ordinal/binned, 8 categorical) each with 256 possible values. FM captures pairwise feature interactions via low-rank embeddings (K=8), which is crucial for tabular data where feature crosses (e.g., education x occupation) matter. It is more parameter-efficient than one-hot linear (label-linear) and faster than MLP/GBDT. Deterministic Adam training on logistic loss.
Failure signal: Dev accuracy ≤ 0.8524 (label-linear) or training exceeds 20min/8GB.
```

```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Each of d columns (bytes 0..255) gets a linear weight and a K-dim embedding. Binary logistic loss with Adam.
Exported: magic 0x464D3130, d, K, C=2; float32 bias, W[d][256], V[d][256][K] (little-endian)."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, EPOCHS = 1, 0.01, 1e-4, 256, 20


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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # 0 or 1
    d = X.shape[1]
    C = card["classes"]
    assert C == 2, "FM binary only"
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    bias = np.float32(0.0)
    W = np.zeros((d, 256), dtype=np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_bias, v_bias = 0.0, 0.0
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mV, vV = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]           # (B, d)
            yb = y[idx]           # (B,)
            B = len(idx)

            # Linear part: bias + sum_j W[j, xb[:,j]]
            lin = bias + np.sum(W[np.arange(d)[:, None], xb.T], axis=0)  # (B,)

            # Interaction part
            V_batch = V[np.arange(d)[:, None], xb.T]  # (d, B, K)
            sum_vk = np.sum(V_batch, axis=0)          # (B, K)
            sum_vk2 = np.sum(V_batch ** 2, axis=0)    # (B, K)
            inter = 0.5 * np.sum(sum_vk ** 2 - sum_vk2, axis=1)  # (B,)

            score = lin + inter
            p = 1.0 / (1.0 + np.exp(-score))
            grad = p - yb  # (B,)

            # Gradients
            g_bias = np.mean(grad)
            gW = np.zeros_like(W)
            gV = np.zeros_like(V)

            for j in range(d):
                xj = xb[:, j]  # (B,)
                sum_g = np.bincount(xj, weights=grad, minlength=256)  # (256,)
                gW[j] = sum_g / B + L2 * W[j]

                for k in range(K):
                    weighted = grad * sum_vk[:, k]
                    sum_w = np.bincount(xj, weights=weighted, minlength=256)
                    gV[j, :, k] = (sum_w - V[j, :, k] * sum_g) / B + L2 * V[j, :, k]

            # Adam update
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # W
            mW = beta1 * mW + (1 - beta1) * gW
            vW = beta2 * vW + (1 - beta2) * gW * gW
            mW_hat = mW / (1 - beta1 ** t)
            vW_hat = vW / (1 - beta2 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + eps)

            # V
            mV = beta1 * mV + (1 - beta1) * gV
            vV = beta2 * vV + (1 - beta2) * gV * gV
            mV_hat = mV / (1 - beta1 ** t)
            vV_hat = vV / (1 - beta2 ** t)
            V -= LR * mV_hat / (np.sqrt(vV_hat) + eps)

    # Pack weights
    # magic, d, K, C
    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += np.array([bias], dtype="<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (one per column). Output: 1 byte class (0 or 1).
 * Weights: magic 0x464D3130, int32 d, K, C; float32 bias, W[d][256], V[d][256][K]. */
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
    if (C != 2 || d < 1 || K < 1 || d > 256 || K > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *W = p + 1;
    const float *V = W + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = bias;
        // Linear part
        for (int j = 0; j < d; j++) score += W[(long)j * 256 + xi[j]];

        // Interaction part
        for (int kk = 0; kk < K; kk++) {
            float sum_vk = 0.0f, sum_vk2 = 0.0f;
            for (int j = 0; j < d; j++) {
                float v = V[((long)j * 256 + xi[j]) * K + kk];
                sum_vk += v;
                sum_vk2 += v * v;
            }
            score += 0.5f * (sum_vk * sum_vk - sum_vk2);
        }

        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```