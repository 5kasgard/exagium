```hypothesis
Factorization Machines (FM) explicitly model all pairwise feature interactions via low-rank latent vectors, which is ideal for the Adult dataset's mix of 6 ordinal (quantile-binned) and 8 categorical features. FMs often match or exceed GBDT on tabular data with categorical variables while being much faster at inference (O(d*k) vs tree traversal). With k=8 latent factors, the model has ~32K parameters and should beat label-gbdt's 0.8664 dev accuracy. Failure would be dev accuracy ≤ 0.8664 or inference cost > 7570 Ir/item.
```
```python
"""Factorization Machine for tabular label tasks: linear + pairwise interactions via latent factors.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Exports: int32 magic 0x464D5442, d, k, C; float32 w0, w[d][256], V[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-5, 256, 600000, 100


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

    # Parameters: w0 (scalar), w[d, 256], V[d, 256, K]
    w0 = np.float32(0.0)
    w = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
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
            B = xb.shape[0]

            # Linear part: w0 + sum_i w[i, xb[:,i]]
            lin = w0 + w[np.arange(d), xb.T].sum(axis=0)          # (B,)

            # FM interaction: 0.5 * sum_f [(sum_i V[i, xi, f])^2 - sum_i V[i, xi, f]^2]
            Vb = V[np.arange(d), xb.T]          # (d, B, K) -> transpose to (B, d, K)
            Vb = np.transpose(Vb, (1, 0, 2))    # (B, d, K)
            S = Vb.sum(axis=1)                  # (B, K)
            S2 = (Vb * Vb).sum(axis=1)          # (B, K)
            inter = 0.5 * ((S * S - S2).sum(axis=1))   # (B,)

            logit = lin + inter                 # (B,)

            # Logistic loss gradient: sigmoid(logit) - y
            p = 1.0 / (1.0 + np.exp(-logit))    # (B,)
            grad = (p - yb).astype(np.float32)  # (B,)

            # Gradients
            gw0 = grad.mean()
            gw = np.zeros_like(w)
            gV = np.zeros_like(V)

            # Linear weights gradient: for each i, v: mean(grad * 1{x_i=v})
            for i in range(d):
                vals = xb[:, i]
                np.add.at(gw[i], vals, grad)
            gw /= B
            gw += L2 * w

            # V gradient: for each i, v, f: mean(grad * (S_f - V[i,v,f]) * 1{x_i=v})
            # S is (B, K), Vb is (B, d, K)
            # For each sample b, feature i: grad[b] * (S[b] - Vb[b,i])
            gV_acc = grad[:, None, None] * (S[:, None, :] - Vb)  # (B, d, K)
            for i in range(d):
                vals = xb[:, i]
                np.add.at(gV[i], vals, gV_acc[:, i, :])
            gV /= B
            gV += L2 * V

            # Adam update
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * gw * gw
            w -= LR * (m_w / (1 - beta1 ** t)) / (np.sqrt(v_w / (1 - beta2 ** t)) + eps)
            # V
            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * gV * gV
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

    # Pack weights: magic, d, K, C; w0; w[d][256]; V[d][256][K]
    out = struct.pack("<4i", 0x464D5442, d, K, C)
    out += np.array([w0], dtype="<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (0 or 1).
 * Weights format: int32 magic=0x464D5442, d, K, C; float32 w0, w[d][256], V[d][256][K]. */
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
    if (nw < 16 || hd[0] != 0x464D5442) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d < 1 || d > 256 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w = p + 1;                          // [d][256]
    const float *V = p + 1 + d * 256;                // [d][256][K]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = w0;
        // Linear part
        for (int j = 0; j < d; j++) logit += w[(long)j * 256 + xi[j]];

        // FM interaction: 0.5 * sum_f [(sum_j V[j][xi[j]][f])^2 - sum_j V[j][xi[j]][f]^2]
        float inter = 0.0f;
        for (int f = 0; f < K; f++) {
            float sum = 0.0f, sum_sq = 0.0f;
            for (int j = 0; j < d; j++) {
                float v = V[((long)j * 256 + xi[j]) * K + f];
                sum += v;
                sum_sq += v * v;
            }
            inter += 0.5f * (sum * sum - sum_sq);
        }
        logit += inter;

        // Binary classification: class 1 if logit > 0 else 0
        best = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```