```hypothesis
Factorization Machine (FM) with 8-dimensional embeddings per field-value pair (14 fields × 256 values). Captures pairwise feature interactions crucial for tabular data (e.g., education × occupation) while maintaining O(d·k) inference cost via the sum-of-squares trick. If dev accuracy ≤ 0.8524 (label-linear) or inference cost ≥ 2× label-linear, the hypothesis fails.
```

```python
"""Factorization Machine for tabular classification: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. 14 fields, 256 values each, K=8 embeddings. Adam lr=0.01, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100
MAGIC = 0x464D0001  # "FM"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 14
    C = card["classes"]  # 2
    assert C == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Parameters
    bias = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    V = (rng.uniform(-1, 1, (d, 256, K)) * math.sqrt(6.0 / (256 * K))).astype(np.float32)

    # Adam state
    mb, vb = 0.0, 0.0
    mw, vw = np.zeros_like(w), np.zeros_like(w)
    mV, vV = np.zeros_like(V), np.zeros_like(V)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb = X[idx]  # (B, d)
            yb = y[idx]  # (B,)
            B = len(yb)

            # Forward
            linear = bias + np.sum(w[np.arange(d), Xb.T], axis=0)  # (B,)
            sum_V = np.zeros((B, K), dtype=np.float32)
            sum_V_sq = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                vj = V[j, Xb[:, j]]  # (B, K)
                sum_V += vj
                sum_V_sq += vj * vj
            interaction = 0.5 * np.sum(sum_V * sum_V - sum_V_sq, axis=1)  # (B,)
            logit = linear + interaction  # (B,)

            # Sigmoid and gradient
            p = 1.0 / (1.0 + np.exp(-logit))
            grad_logit = (p - yb).astype(np.float32)  # (B,)

            # Gradients
            g_bias = grad_logit.mean()
            g_w = np.zeros_like(w)
            g_V = np.zeros_like(V)

            for j in range(d):
                vals = Xb[:, j]
                np.add.at(g_w[j], vals, grad_logit)
                vj = V[j, vals]  # (B, K)
                diff = sum_V - vj  # (B, K)
                g = grad_logit[:, None] * diff  # (B, K)
                np.add.at(g_V[j], vals, g)

            g_w /= B
            g_V /= B
            g_w += L2 * w
            g_V += L2 * V

            # Adam update
            t += 1
            mb = 0.9 * mb + 0.1 * g_bias
            vb = 0.999 * vb + 0.001 * g_bias * g_bias
            bias -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
            mw = 0.9 * mw + 0.1 * g_w
            vw = 0.999 * vw + 0.001 * g_w * g_w
            w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
            mV = 0.9 * mV + 0.1 * g_V
            vV = 0.999 * vV + 0.001 * g_V * g_V
            V -= LR * (mV / (1 - 0.9 ** t)) / (np.sqrt(vV / (1 - 0.999 ** t)) + 1e-8)

    # Write weights: magic, d, K, C; bias; w[d*256]; V[d*256*K] (all little-endian float32)
    out = struct.pack("<4i", MAGIC, d, K, C)
    out += np.array([bias], dtype="<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d=14). Output: 1 byte class (0 or 1).
 * Weights: magic, d, K, C; float bias; float w[d*256]; float V[d*256*K] */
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
    if (d != 14 || K != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *w = p + 1;
    const float *V = w + d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = malloc(sizeof(float) * K);
    float *sum_V_sq = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = bias;
        for (int kk = 0; kk < K; kk++) { sum_V[kk] = 0.0f; sum_V_sq[kk] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            linear += w[j * 256 + val];
            const float *v = V + (j * 256 + val) * K;
            for (int kk = 0; kk < K; kk++) {
                float vk = v[kk];
                sum_V[kk] += vk;
                sum_V_sq[kk] += vk * vk;
            }
        }

        float interaction = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            interaction += sum_V[kk] * sum_V[kk] - sum_V_sq[kk];
        }
        interaction *= 0.5f;

        float logit = linear + interaction;
        float prob = 1.0f / (1.0f + expf(-logit));
        unsigned char best = (prob > 0.5f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```