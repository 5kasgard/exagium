```hypothesis
Factorization Machine (rank 8) captures pairwise feature interactions with low-rank latent vectors,
improving on linear models for tabular data with mixed categorical/ordinal features.
It should beat label-linear (0.8524) while staying far faster than GBDT/KNN.
If dev accuracy ≤ 0.8524 or inference cost exceeds label-linear by >2×, the approach fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (fixed, no tuning on held-out data)
K = 8                # FM rank
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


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
    assert C == 2, "Binary classification only"

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    rng = np.random.default_rng(SEED)

    # Parameters: bias, w[d,256], V[d,256,K]
    bias = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)

    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward pass
            logits = np.full(B, bias, dtype=np.float32)
            for j in range(d):
                logits += w[j, xb[:, j]]

            sumV = np.zeros((B, K), dtype=np.float32)
            sum_sq = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                vj = V[j, xb[:, j], :]          # (B, K)
                sumV += vj
                sum_sq += vj * vj
            interaction = 0.5 * np.sum(sumV * sumV - sum_sq, axis=1)
            logits += interaction

            pred = 1.0 / (1.0 + np.exp(-logits))
            grad_logit = pred - yb               # (B,)

            # Gradients
            db = np.mean(grad_logit)
            dw = np.zeros_like(w)
            dV = np.zeros_like(V)

            for b in range(B):
                g = grad_logit[b]
                for j in range(d):
                    val = xb[b, j]
                    dw[j, val] += g
                    dV[j, val] += g * (sumV[b] - V[j, val])

            dw /= B
            dV /= B
            db /= B

            # L2 regularization
            dw += L2 * w
            dV += L2 * V

            # Adam updates
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * db
            v_bias = beta2 * v_bias + (1 - beta2) * db * db
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # w
            m_w = beta1 * m_w + (1 - beta1) * dw
            v_w = beta2 * v_w + (1 - beta2) * dw * dw
            m_hat = m_w / (1 - beta1 ** t)
            v_hat = v_w / (1 - beta2 ** t)
            w -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # V
            m_V = beta1 * m_V + (1 - beta1) * dV
            v_V = beta2 * v_V + (1 - beta2) * dV * dV
            m_hat = m_V / (1 - beta1 ** t)
            v_hat = v_V / (1 - beta2 ** t)
            V -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights.bin
    # Format: magic(0x464D31), d, K, C, bias, w[d*256], V[d*256*K] (all float32 little-endian)
    magic = 0x464D31  # "FM1"
    header = struct.pack("<4i", magic, d, K, C)
    payload = bias.tobytes() + w.astype("<f4").tobytes() + V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + payload)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (rank K) for binary classification.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (d=14). Output: one byte class (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K < 1 || d < 1) { fprintf(stderr, "bad header\n"); return 3; }

    long expected = 16 + 4L * (1L + (long)d * 256 * (1L + K));
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *w = p + 1;
    const float *V = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *sumV = (float *)malloc(sizeof(float) * K);
    float *sum_sq = (float *)malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = bias;
        for (int f = 0; f < K; f++) { sumV[f] = 0.0f; sum_sq[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            int idx = xi[j];
            logit += w[(long)j * 256 + idx];
            const float *vj = V + ((long)j * 256 + idx) * K;
            for (int f = 0; f < K; f++) {
                float val = vj[f];
                sumV[f] += val;
                sum_sq[f] += val * val;
            }
        }
        float interaction = 0.0f;
        for (int f = 0; f < K; f++) interaction += sumV[f] * sumV[f] - sum_sq[f];
        logit += 0.5f * interaction;

        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```