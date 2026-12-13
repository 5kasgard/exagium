```hypothesis
Factorization Machine (FM) with latent dimension k=8. FMs capture pairwise feature interactions efficiently (O(d*k) params), crucial for Adult where interactions like education×occupation are predictive. Adds ~28K params over linear, trains fast with Adam, inference ~112 ops/item. Expected to beat label-linear (0.8524) and approach label-gbdt (0.8664) at lower cost. Failure: if interactions are weak or overfitting occurs, accuracy stays near linear baseline.
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Encodes each of d=14 columns as 256 categories.
FM: w0 + sum_j w[j,x_j] + sum_f ( (sum_j v[j,x_j,f])^2 - sum_j v[j,x_j,f]^2 ) / 2.
Adam lr=1e-2, L2=1e-5 on v, minibatch 256, epochs min(50, ceil(300000/n)). Binary: output 1 if score>0 else 0.
Weights: magic 0x464D3130, d, k, C=2; float32 w0, w[d][256], v[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2_V, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-5, 256, 300000, 50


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
    rng = np.random.default_rng(SEED)

    # FM parameters
    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    v = (rng.uniform(-0.01, 0.01, (d, 256, K)) * np.sqrt(1.0 / K)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_v, v_v = np.zeros_like(v), np.zeros_like(v)
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(yb)

            # Linear term: w0 + sum_j w[j, x_j]
            lin = w0 + np.sum(w[np.arange(d), xb.T], axis=0)  # (B,)

            # Factor term: sum_f ( (sum_j v[j,x_j,f])^2 - sum_j v[j,x_j,f]^2 ) / 2
            # v[xb] shape: (B, d, K)
            v_x = v[np.arange(d), xb.T].transpose(1, 0, 2)    # (B, d, K)
            sum_v = np.sum(v_x, axis=1)                       # (B, K)
            sum_v2 = np.sum(v_x * v_x, axis=1)                # (B, K)
            factor = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)  # (B,)

            score = lin + factor                              # (B,)
            # Logistic loss gradient w.r.t score
            p = 1.0 / (1.0 + np.exp(-score))
            grad = (p - yb).astype(np.float32)                # (B,)

            # Gradients
            # w0
            gw0 = np.mean(grad)
            # w[j, x_j]
            gw = np.zeros_like(w)
            for j in range(d):
                np.add.at(gw[j], xb[:, j], grad)
            gw /= B
            # v[j, x_j, f]
            gv = np.zeros_like(v)
            for j in range(d):
                xj = xb[:, j]                 # (B,)
                v_xj = v[j, xj]               # (B, K)
                # d/dv = grad * (sum_v - v_xj)  [since d(factor)/dv = sum_v - v_xj]
                # grad shape (B,), sum_v (B,K), v_xj (B,K)
                gv_j = grad[:, None] * (sum_v - v_xj)
                np.add.at(gv[j], xj, gv_j)
            gv /= B
            # L2 on v only
            gv += L2_V * v

            t += 1
            # Adam updates
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + eps)

            # w
            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * gw * gw
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + eps)

            # v
            m_v = beta1 * m_v + (1 - beta1) * gv
            v_v = beta2 * v_v + (1 - beta2) * gv * gv
            m_v_hat = m_v / (1 - beta1 ** t)
            v_v_hat = v_v / (1 - beta2 ** t)
            v -= LR * m_v_hat / (np.sqrt(v_v_hat) + eps)

    # Write weights
    # magic, d, k, C
    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (0 or 1).
 * Weights: magic 0x464D3130, d, k, C; float32 w0, w[d][256], v[d][256][k].
 * Score = w0 + sum_j w[j,x_j] + sum_f ( (sum_j v[j,x_j,f])^2 - sum_j v[j,x_j,f]^2 ) / 2 */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d < 1 || d > 256 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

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

        float score = w0;
        for (int f = 0; f < K; f++) { sum_v[f] = 0.0f; sum_v2[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char xj = xi[j];
            score += w[(long)j * 256 + xj];
            const float *vj = v + ((long)j * 256 + xj) * K;
            for (int f = 0; f < K; f++) {
                float vjf = vj[f];
                sum_v[f] += vjf;
                sum_v2[f] += vjf * vjf;
            }
        }
        for (int f = 0; f < K; f++) {
            score += 0.5f * (sum_v[f] * sum_v[f] - sum_v2[f]);
        }

        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```