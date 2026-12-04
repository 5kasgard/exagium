```hypothesis
Family: label-fm (Factorization Machine with binary logit). 
Why: Adult income has strong feature interactions (e.g., education×occupation). FM captures all pairwise interactions in O(d·k) time (d=14, k=8) using a single latent vector per feature-value, adding only ~15k params over linear. 
Failure: dev accuracy ≤ 0.8524 (label-linear) or inference cost > 719 Ir/item.
```

```python
"""Factorization Machine for tabular label tasks: 
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Model: logit = bias + Σ_f L[f, x_f] + ½( (Σ_f V[f, x_f])² - Σ_f V[f, x_f]² )
Exported as: magic(0x464D4C31), d, k, C=1; float32 L[d*256], V[d*256*k], bias."""
import json, math, struct, sys

import numpy as np

K = 8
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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]  # 2, but we use binary logit
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Parameters
    L = np.zeros((d, 256), dtype=np.float32)          # linear weights
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)  # interaction embeddings
    bias = np.float32(0.0)

    # Adam state
    mL, vL = np.zeros_like(L), np.zeros_like(L)
    mV, vV = np.zeros_like(V), np.zeros_like(V)
    mb, vb = np.float32(0.0), np.float32(0.0)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            m = len(yb)

            # Gather embeddings for the batch
            Lb = L[np.arange(d)[:, None], xb.T]               # (d, m)
            Vb = V[np.arange(d)[:, None], xb.T]               # (d, m, K)

            # Linear part
            linear = bias + Lb.sum(axis=0)                    # (m,)

            # Interaction part: sum_f V_f -> (m, K)
            sumV = Vb.sum(axis=0)                             # (m, K)
            sumV2 = (Vb * Vb).sum(axis=0)                     # (m, K)
            inter = 0.5 * ((sumV * sumV - sumV2).sum(axis=1)) # (m,)

            logit = linear + inter                            # (m,)
            sig = 1.0 / (1.0 + np.exp(-logit))
            g = (sig - yb).astype(np.float32)                 # (m,)

            # Gradients
            g_bias = g.sum()
            g_L = np.zeros_like(L)
            g_V = np.zeros_like(V)

            # For each feature, accumulate gradient contributions
            for f in range(d):
                vals = xb[:, f]                               # (m,)
                # Linear gradient
                np.add.at(g_L[f], vals, g)
                # Interaction gradient: g_i * (sumV_i - V_f_i)
                diff = (g[:, None] * (sumV - Vb[f])).astype(np.float32)  # (m, K)
                np.add.at(g_V[f], vals, diff)

            # L2 regularization
            g_L += L2 * L
            g_V += L2 * V

            t += 1
            # Adam updates
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8
            # bias
            mb = beta1 * mb + (1 - beta1) * g_bias
            vb = beta2 * vb + (1 - beta2) * (g_bias * g_bias)
            bias -= LR * (mb / (1 - beta1 ** t)) / (np.sqrt(vb / (1 - beta2 ** t)) + eps)
            # L
            mL = beta1 * mL + (1 - beta1) * g_L
            vL = beta2 * vL + (1 - beta2) * (g_L * g_L)
            L -= LR * (mL / (1 - beta1 ** t)) / (np.sqrt(vL / (1 - beta2 ** t)) + eps)
            # V
            mV = beta1 * mV + (1 - beta1) * g_V
            vV = beta2 * vV + (1 - beta2) * (g_V * g_V)
            V -= LR * (mV / (1 - beta1 ** t)) / (np.sqrt(vV / (1 - beta2 ** t)) + eps)

    # Pack weights: magic, d, K, 1; then L (d*256), V (d*256*K), bias
    out = struct.pack("<4i", 0x464D4C31, d, K, 1)
    out += L.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += struct.pack("<f", bias)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (0/1). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 1 || d < 1 || K < 1) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 + (long)d * 256 * K + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *L = (const float *)(hd + 4);
    const float *V = L + (long)d * 256;
    const float bias = V[(long)d * 256 * K];

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sumV = (float *)calloc(K, sizeof(float));
    float *sumV2 = (float *)calloc(K, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = bias;
        memset(sumV, 0, K * sizeof(float));
        memset(sumV2, 0, K * sizeof(float));

        for (int f = 0; f < d; f++) {
            unsigned char v = xi[f];
            linear += L[(long)f * 256 + v];
            const float *vf = V + ((long)f * 256 + v) * K;
            for (int j = 0; j < K; j++) {
                float val = vf[j];
                sumV[j] += val;
                sumV2[j] += val * val;
            }
        }

        float inter = 0.0f;
        for (int j = 0; j < K; j++) inter += sumV[j] * sumV[j] - sumV2[j];
        inter *= 0.5f;

        float logit = linear + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sumV); free(sumV2);
    return 0;
}
```