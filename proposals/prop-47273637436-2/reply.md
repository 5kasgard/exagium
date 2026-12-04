```hypothesis
Family: label-fm (Factorization Machine). Adult has strong pairwise interactions (education×occupation, marital-status×relationship, capital-gain×hours-per-week) that linear models miss. A rank-16 FM learns per-value embeddings and computes all pairwise dot products efficiently via (sum v)^2 - sum v^2. It should beat label-linear (0.8524) on accuracy while staying near its inference cost (O(d·k) per item). If dev accuracy ≤ 0.8524 or instructions/item > 2× label-linear, the hypothesis fails.
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Learns bias per feature value + rank-k embeddings for all pairwise interactions.
Exports: magic 0x464D0001, d, k, C; float32 w0, w[d][256], V[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 16
SEED, LR, L2_V, L2_W, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 1e-5, 64, 600000, 100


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
    C = card["classes"]
    assert C == 2
    rng = np.random.default_rng(SEED)

    # FM parameters
    w0 = np.array(0.0, dtype=np.float32)
    w = np.zeros((d, 256), dtype=np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K)).astype(np.float32))

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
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

            # ---- forward ----
            # linear term: w0 + sum_j w[j, x_j]
            lin = w0 + np.sum(w[np.arange(d), xb.T], axis=0)   # (B,)

            # interaction: 0.5 * ( (sum_j V[j,x_j])^2 - sum_j V[j,x_j]^2 ).sum(axis=1)
            V_x = V[np.arange(d), xb.T]      # (d, B, K)
            sum_V = np.sum(V_x, axis=0)      # (B, K)
            sum_V2 = np.sum(V_x * V_x, axis=0)
            inter = 0.5 * np.sum(sum_V * sum_V - sum_V2, axis=1)   # (B,)

            logit = lin + inter                # (B,)
            # logistic loss gradient: sigmoid(logit) - y
            p = 1.0 / (1.0 + np.exp(-logit))
            grad = (p - yb).astype(np.float32)    # (B,)

            # ---- backward ----
            # w0
            g_w0 = grad.mean()
            # w[j, v]
            g_w = np.zeros_like(w)
            for j in range(d):
                vals = xb[:, j]
                np.add.at(g_w[j], vals, grad)
            g_w /= B
            g_w += L2_W * w

            # V[j, v, k]
            g_V = np.zeros_like(V)
            for j in range(d):
                V_j = V_x[j]           # (B, K)
                # d(inter)/dV_j = (sum_V - V_j) * grad[:,None]
                d_inter = (sum_V - V_j) * grad[:, None]
                vals = xb[:, j]
                for k in range(K):
                    np.add.at(g_V[j, :, k], vals, d_inter[:, k])
            g_V /= B
            g_V += L2_V * V

            # ---- Adam update ----
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + eps)

            # w
            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + eps)

            # V
            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            m_V_hat = m_V / (1 - beta1 ** t)
            v_V_hat = v_V / (1 - beta2 ** t)
            V -= LR * m_V_hat / (np.sqrt(v_V_hat) + eps)

    # ---- serialize ----
    magic = 0x464D0001
    out = struct.pack("<4i", magic, d, K, C)
    out += w0.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (0 or 1).
 * Weights: magic, d, k, C; float32 w0, w[d][256], V[d][256][k]. */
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d < 1 || K < 1 || K > 64) { fprintf(stderr, "bad weights header\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;                          // d * 256
    const float *V = w + (long)d * 256;              // d * 256 * K
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = malloc(sizeof(float) * K);
    float *sum_V2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // linear term
        float lin = w0;
        for (int j = 0; j < d; j++) lin += w[(long)j * 256 + xi[j]];

        // interaction term: 0.5 * sum_k ( (sum_j V_jk)^2 - sum_j V_jk^2 )
        for (int kk = 0; kk < K; kk++) { sum_V[kk] = 0.0f; sum_V2[kk] = 0.0f; }
        for (int j = 0; j < d; j++) {
            const float *Vj = V + ((long)j * 256 + xi[j]) * K;
            for (int kk = 0; kk < K; kk++) {
                float v = Vj[kk];
                sum_V[kk] += v;
                sum_V2[kk] += v * v;
            }
        }
        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            float s = sum_V[kk];
            inter += 0.5f * (s * s - sum_V2[kk]);
        }

        float logit = lin + inter;
        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```