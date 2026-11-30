```hypothesis
Factorization Machine (FM) with 8-dimensional embeddings captures pairwise feature interactions
that a linear model misses, while inference stays at O(d·k) ≈ 112 multiply-adds per item.
On Adult (14 features, 256 values each) this should exceed label-linear’s 0.8524 accuracy
and stay well below 1000 Ir/item. If dev accuracy ≤ 0.8524 or Ir/item ≥ 1000, the model fails.
```

```python
"""Factorization Machine for tabular label tasks: ./infer weights.bin in.rec N
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

K = 8                 # embedding size
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 256, 600000, 20
MAGIC = 0x464D3132    # 'FM12' little-endian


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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)   # 0 / 1
    d = card["input"]["bytes"]
    C = card["classes"]          # 2
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # parameters: w0 (scalar), w[d*256], V[d*256, K]
    w0 = np.float32(0.0)
    w = np.zeros(d * 256, dtype=np.float32)
    V = (rng.normal(0, 0.01, (d * 256, K))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    idx_base = np.arange(d) * 256
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]                     # (B, d)
            yb = y[idx]                     # (B,)
            B = xb.shape[0]

            # gather indices for each feature
            flat_idx = (idx_base + xb).reshape(-1)          # (B*d,)
            w_x = w[flat_idx].reshape(B, d)                 # (B, d)
            V_x = V[flat_idx].reshape(B, d, K)              # (B, d, K)

            # linear part
            linear = w0 + w_x.sum(axis=1)                   # (B,)

            # interaction part: 0.5 * ( (sum_v)^2 - sum(v^2) )
            sum_v = V_x.sum(axis=1)                         # (B, K)
            sum_v2 = (V_x * V_x).sum(axis=1)                # (B, K)
            inter = 0.5 * ((sum_v * sum_v).sum(axis=1) - sum_v2.sum(axis=1))   # (B,)

            logit = linear + inter                          # (B,)
            # binary cross-entropy gradient wrt logit
            p = 1.0 / (1.0 + np.exp(-logit))                # sigmoid
            grad_logit = (p - yb).astype(np.float32)        # (B,)

            # gradients
            gw0 = grad_logit.mean()
            gw = np.zeros_like(w)
            gV = np.zeros_like(V)

            # linear weights gradient
            np.add.at(gw, flat_idx, grad_logit.repeat(d))

            # embedding gradients
            # d(inter)/dV_x = sum_v - V_x   (broadcast over d)
            grad_V_x = (grad_logit[:, None, None] * (sum_v[:, None, :] - V_x)).reshape(-1, K)
            np.add.at(gV, flat_idx, grad_V_x)

            # L2 regularization
            gw += L2 * w
            gV += L2 * V

            t += 1
            # Adam updates
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (math.sqrt(v_w0 / (1 - beta2 ** t)) + eps)

            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * gw * gw
            w -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)

            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * gV * gV
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

    # pack weights: magic, d, K, C; then w0, w, V (all float32 little-endian)
    out = struct.pack("<4i", MAGIC, d, K, C)
    out += np.array([w0], dtype="<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Each input record = d bytes; output = 1 byte (class 0/1). */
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
    if (nw < 16 || hd[0] != 0x464D3132) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || K <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    size_t expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = *p++;                     // scalar bias
    const float *w = p; p += d * 256;    // linear weights [d*256]
    const float *V = p;                  // embeddings [d*256][K]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = (float *)malloc(sizeof(float) * K);
    float *sum_v2 = (float *)malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = w0;
        memset(sum_v, 0, K * sizeof(float));
        memset(sum_v2, 0, K * sizeof(float));

        for (int j = 0; j < d; j++) {
            int idx = j * 256 + xi[j];
            linear += w[idx];
            const float *v = V + (long)idx * K;
            for (int kk = 0; kk < K; kk++) {
                float val = v[kk];
                sum_v[kk] += val;
                sum_v2[kk] += val * val;
            }
        }
        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            float sv = sum_v[kk];
            inter += sv * sv - sum_v2[kk];
        }
        inter *= 0.5f;
        float logit = linear + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sum_v); free(sum_v2);
    return 0;
}
```