```hypothesis
Family: label-fm (Factorization Machine, degree-2). Learns a linear weight and a k-dim latent vector per feature value (14 features × 256 values). Logit = bias + Σ W[j][v] + ½ Σ_f ( (Σ_j V[j][v][f])² − Σ_j V[j][v][f]² ). Captures all pairwise interactions at O(d·k) cost (d=14, k=8). Strong inductive bias for sparse categorical/ordinal tabular data; complementary to linear and tree models. Failure if dev accuracy ≤ 0.853 (label-linear) or Ir/item > 1000.
```

```python
"""Factorization Machine (degree 2) for tabular label tasks with byte-encoded features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D3130, d, k, C=2; float32 W[d][256], V[d][256][k], bias."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    assert C == 2
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # W: (d, 256), V: (d, 256, K)
    W = (rng.normal(0, 0.01, (d, 256))).astype(np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)
    bias = np.array([0.0], dtype=np.float32)

    # Adam state
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mV, vV = np.zeros_like(V), np.zeros_like(V)
    mb, vb = np.zeros_like(bias), np.zeros_like(bias)
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)

            # Linear term: (B,)
            lin = bias[0] + np.sum(W[np.arange(d), xb.T], axis=0)

            # Interaction term: 0.5 * sum_f ( (sum_j V_jf)^2 - sum_j V_jf^2 )
            # V_xb: (B, d, K)
            V_xb = V[np.arange(d), xb.T].transpose(1, 0, 2)
            sum_V = V_xb.sum(axis=1)                 # (B, K)
            sum_V_sq = (V_xb * V_xb).sum(axis=1)     # (B, K)
            inter = 0.5 * np.sum(sum_V * sum_V - sum_V_sq, axis=1)  # (B,)

            logit = lin + inter
            p = sigmoid(logit)                       # P(y=1)
            # Gradient of BCE: p - y
            grad = (p - yb).astype(np.float32)       # (B,)

            # Gradients
            # dL/dW[j][v] = sum_{i: xb[i,j]=v} grad[i]
            # dL/dV[j][v][f] = sum_{i: xb[i,j]=v} grad[i] * (sum_{j'} V[j'][xb[i,j']][f] - V[j][v][f])
            # dL/dbias = sum grad

            # Linear weight grads
            gW = np.zeros_like(W)
            for j in range(d):
                np.add.at(gW[j], xb[:, j], grad)

            # Latent vector grads
            gV = np.zeros_like(V)
            # For each feature j, each sample i: grad[i] * (sum_V[i] - V_xb[i,j])
            # sum_V is (B, K), V_xb is (B, d, K)
            diff = sum_V[:, None, :] - V_xb          # (B, d, K)
            # grad is (B,) -> (B, 1, 1) for broadcasting
            gV_contrib = grad[:, None, None] * diff  # (B, d, K)
            for j in range(d):
                np.add.at(gV[j], xb[:, j], gV_contrib[:, j, :])

            gbias = grad.sum()

            # L2 regularization
            gW += L2 * W
            gV += L2 * V

            t += 1
            # Adam updates
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            mW = beta1 * mW + (1 - beta1) * gW
            vW = beta2 * vW + (1 - beta2) * (gW * gW)
            mW_hat = mW / (1 - beta1 ** t)
            vW_hat = vW / (1 - beta2 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + eps)

            mV = beta1 * mV + (1 - beta1) * gV
            vV = beta2 * vV + (1 - beta2) * (gV * gV)
            mV_hat = mV / (1 - beta1 ** t)
            vV_hat = vV / (1 - beta2 ** t)
            V -= LR * mV_hat / (np.sqrt(vV_hat) + eps)

            mb = beta1 * mb + (1 - beta1) * gbias
            vb = beta2 * vb + (1 - beta2) * (gbias * gbias)
            mb_hat = mb / (1 - beta1 ** t)
            vb_hat = vb / (1 - beta2 ** t)
            bias -= LR * mb_hat / (np.sqrt(vb_hat) + eps)

    # Pack weights: magic, d, K, C; then W (d*256), V (d*256*K), bias
    out = struct.pack("<4i", 0x464D3130, d, K, C)
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (degree 2) inference: ./infer weights.bin in.rec N
 * Input record: d bytes (feature values 0..255). Output: 1 byte class (0 or 1).
 * Weights format: magic 0x464D3130, int32 d, K, C; float32 W[d][256], V[d][256][K], bias. */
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
    if (C != 2 || d <= 0 || K <= 0 || d > 256 || K > 256) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 + (long)d * 256 * K + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *W = (const float *)(hd + 4);
    const float *V = W + (long)d * 256;
    const float *bias = V + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = bias[0];
        memset(sum_V, 0, sizeof(float) * K);

        for (int j = 0; j < d; j++) {
            int v = xi[j];
            logit += W[(long)j * 256 + v];
            const float *Vjv = V + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) sum_V[f] += Vjv[f];
        }

        float inter = 0.0f;
        for (int f = 0; f < K; f++) {
            float sv = sum_V[f];
            // subtract sum of squares: need to recompute or accumulate
            // We'll accumulate sum of squares in the loop above? Let's do it in a second pass.
            // Actually, we can compute sum_V_sq in the same loop.
        }
        // Re-loop for sum of squares (cache friendly, d=14 small)
        float sum_V_sq[16]; // K <= 256 but we know K=8, stack alloc max 16
        memset(sum_V_sq, 0, sizeof(float) * K);
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            const float *Vjv = V + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = Vjv[f];
                sum_V_sq[f] += val * val;
            }
        }
        for (int f = 0; f < K; f++) {
            float sv = sum_V[f];
            inter += 0.5f * (sv * sv - sum_V_sq[f]);
        }
        logit += inter;

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sum_V);
    return 0;
}
```