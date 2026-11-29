```hypothesis
Factorization Machine (label-fm) with 8-d embeddings per feature-value. Captures all pairwise interactions in O(d*k) time, ideal for tabular data with mixed categorical/ordinal features where interactions (e.g., education×occupation) matter. Beats linear by modeling feature crosses without feature explosion. If dev accuracy ≤0.8524, interactions don't help or k=8 is insufficient.
```

```python
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, EPOCHS = 1, 0.01, 1e-4, 256, 50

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
    d = X.shape[1]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # FM parameters: w0, w[d,256], v[d,256,K]
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    v = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w = np.zeros_like(w); v_w = np.zeros_like(w)
    m_v = np.zeros_like(v); v_v = np.zeros_like(v)
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xi = X[idx]           # (B, d)
            yi = y[idx]           # (B,)
            B = len(yi)

            # Forward
            # Linear part
            linear = w0 + np.sum(w[np.arange(d), xi.T], axis=0)  # (B,)
            # Interaction part: 0.5 * ( (sum v)^2 - sum v^2 )
            v_xi = v[np.arange(d), xi.T]  # (d, B, K)
            sum_v = np.sum(v_xi, axis=0)  # (B, K)
            sum_v2 = np.sum(v_xi * v_xi, axis=0)  # (B, K)
            inter = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)  # (B,)
            score = linear + inter  # (B,)

            # Sigmoid loss gradient
            p = 1.0 / (1.0 + np.exp(-score))
            grad = (p - yi).astype(np.float32)  # (B,)

            # Gradients
            gw0 = np.mean(grad)
            gw = np.zeros_like(w)
            gv = np.zeros_like(v)

            # Linear gradients
            for j in range(d):
                vals = xi[:, j]
                for val in range(256):
                    mask = (vals == val)
                    if np.any(mask):
                        gw[j, val] = np.mean(grad[mask])

            # Interaction gradients
            # d(inter)/d(v_jk) = v_jk * (sum_v_k - v_jk) = v_jk * (sum_{l!=j} v_lk)
            # For each sample, for each feature j, for each dim k:
            # gv[j, xi_j, k] += grad * v[j, xi_j, k] * (sum_v[sample, k] - v[j, xi_j, k])
            for j in range(d):
                v_j = v_xi[j]  # (B, K)
                # sum_v is (B, K), v_j is (B, K)
                factor = grad[:, None] * v_j * (sum_v - v_j)  # (B, K)
                for val in range(256):
                    mask = (xi[:, j] == val)
                    if np.any(mask):
                        gv[j, val] += np.sum(factor[mask], axis=0)

            # L2 regularization
            gw += L2 * w
            gv += L2 * v

            # Adam update
            t += 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * (gw0 * gw0)
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * (gw * gw)
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + eps)
            # v
            m_v = beta1 * m_v + (1 - beta1) * gv
            v_v = beta2 * v_v + (1 - beta2) * (gv * gv)
            m_v_hat = m_v / (1 - beta1 ** t)
            v_v_hat = v_v / (1 - beta2 ** t)
            v -= LR * m_v_hat / (np.sqrt(v_v_hat) + eps)

    # Pack weights: magic, d, K, C; w0; w[d*256]; v[d*256*K]
    magic = 0x464D3130  # "FM10"
    C = 2
    out = struct.pack("<4i", magic, d, K, C)
    out += struct.pack("<f", w0)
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K <= 0 || K > 64 || d <= 0 || d > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = *p++;                     // w0
    const float *w = p; p += d * 256;    // w[d][256]
    const float *v = p;                  // v[d][256][K]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part
        float score = w0;
        for (int j = 0; j < d; j++) score += w[j * 256 + xi[j]];

        // Interaction part: 0.5 * sum_k ( (sum_j v_jk)^2 - sum_j v_jk^2 )
        memset(sum_v, 0, K * sizeof(float));
        memset(sum_v2, 0, K * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *vj = v + (j * 256 + xi[j]) * K;
            for (int kk = 0; kk < K; kk++) {
                float val = vj[kk];
                sum_v[kk] += val;
                sum_v2[kk] += val * val;
            }
        }
        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            float sv = sum_v[kk];
            inter += sv * sv - sum_v2[kk];
        }
        score += 0.5f * inter;

        // Sigmoid and classify
        float prob = 1.0f / (1.0f + expf(-score));
        unsigned char cls = (prob > 0.5f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```