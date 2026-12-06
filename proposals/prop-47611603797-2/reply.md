```hypothesis
Family: label-fm (Factorization Machine with per-value embeddings).
Why: Adult has 14 categorical/ordinal features where pairwise interactions (e.g., education×occupation, capital-gain×hours) are predictive; FM captures all O(d²) interactions with only O(k·d·256) parameters (k=8 → ~130 KB). The input is already quantized to 256 bins per feature, making per-value embeddings natural.
Failure: If dev accuracy ≤ 0.8524 (label-linear) or inference cost exceeds label-linear by >2×, the interaction modeling isn't paying off.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
K = 8                # latent dimension
LR = 0.01            # Adam learning rate
L2 = 1e-4            # L2 regularization
BATCH = 256          # minibatch size
TARGET_SAMPLES = 600000
MAX_EPOCHS = 50
SEED = 1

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
    assert C == 2, "label-fm only supports binary classification"
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Parameters: bias, W[d, 256], V[d, 256, K]
    bias = np.float32(0.0)
    W = np.zeros((d, 256), dtype=np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_bias = np.float32(0.0); v_bias = np.float32(0.0)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mV = np.zeros_like(V); vV = np.zeros_like(V)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(TARGET_SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(idx)

            # Forward
            linear = bias
            for j in range(d):
                linear += W[j, xb[:, j]]
            sum_v = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                sum_v += V[j, xb[:, j]]
            sum_sq = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                vj = V[j, xb[:, j]]
                sum_sq += vj * vj
            interaction = 0.5 * np.sum(sum_v * sum_v - sum_sq, axis=1)
            score = linear + interaction
            p = 1.0 / (1.0 + np.exp(-score))
            g = (p - yb).astype(np.float32)  # (B,)

            # Gradients
            dbias = g.mean().astype(np.float32)
            dW = np.zeros_like(W)
            dV = np.zeros_like(V)
            for j in range(d):
                np.add.at(dW[j], xb[:, j], g)
                vj = V[j, xb[:, j]]
                grad_v = g[:, None] * (sum_v - vj)
                np.add.at(dV[j], xb[:, j], grad_v)

            # L2 regularization
            dW += L2 * W
            dV += L2 * V

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            m_bias = beta1 * m_bias + (1 - beta1) * dbias
            v_bias = beta2 * v_bias + (1 - beta2) * dbias * dbias
            m_bias_hat = m_bias / (1 - beta1 ** t)
            v_bias_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_bias_hat / (np.sqrt(v_bias_hat) + eps)

            mW = beta1 * mW + (1 - beta1) * dW
            vW = beta2 * vW + (1 - beta2) * dW * dW
            mW_hat = mW / (1 - beta1 ** t)
            vW_hat = vW / (1 - beta2 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + eps)

            mV = beta1 * mV + (1 - beta1) * dV
            vV = beta2 * vV + (1 - beta2) * dV * dV
            mV_hat = mV / (1 - beta1 ** t)
            vV_hat = vV / (1 - beta2 ** t)
            V -= LR * mV_hat / (np.sqrt(vV_hat) + eps)

    # Save weights
    magic = 0x464D3132  # "FM12" little-endian
    out = struct.pack("<4i", magic, d, K, C)
    out += struct.pack("<f", bias)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine for binary label tasks with byte features.
 * ./infer weights.bin in.rec N
 * Input: d bytes per record (d from weights). Output: one byte class (0 or 1). */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x464D3132) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t d = *(int32_t*)(wb + 4);
    int32_t K = *(int32_t*)(wb + 8);
    int32_t C = *(int32_t*)(wb + 12);
    if (C != 2) { fprintf(stderr, "only binary classification supported\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(wb + 16);
    float bias = *ptr++;
    float *W = ptr; ptr += d * 256;
    float *V = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = bias;
        for (int j = 0; j < d; j++) score += W[j * 256 + xi[j]];

        memset(sum_v, 0, sizeof(float) * K);
        for (int j = 0; j < d; j++) {
            float *vj = V + (j * 256 + xi[j]) * K;
            for (int kk = 0; kk < K; kk++) sum_v[kk] += vj[kk];
        }
        float sum_v_sq = 0.0f, sum_sq_total = 0.0f;
        for (int kk = 0; kk < K; kk++) sum_v_sq += sum_v[kk] * sum_v[kk];
        for (int j = 0; j < d; j++) {
            float *vj = V + (j * 256 + xi[j]) * K;
            for (int kk = 0; kk < K; kk++) sum_sq_total += vj[kk] * vj[kk];
        }
        score += 0.5f * (sum_v_sq - sum_sq_total);

        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```