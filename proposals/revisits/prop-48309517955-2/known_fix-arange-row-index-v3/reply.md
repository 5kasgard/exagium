```hypothesis
Family: label-fm (factorization machine with binary cross-entropy).
Why: Adult has strong feature interactions (e.g., education × occupation). A low-rank FM captures pairwise interactions with O(d·K) parameters and inference cost, often beating linear models on tabular data. With K=8 it stays fast and deterministic.
Failure signal: dev accuracy ≤ 0.8524 (label-linear) or inference cost ≥ label-linear.
```

```python
"""Factorization Machine for tabular label tasks (binary).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weight format: magic 0x464D4C31, d, K, C; float32 w0, W[d*256], V[d*256*K]."""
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
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2, "FM binary only"
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # parameters: w0 (scalar), W[d,256], V[d,256,K]
    w0 = np.float32(0.0)
    W = rng.normal(0, 0.01, size=(d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, size=(d, 256, K)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    # Precompute indices for gathering
    # We'll loop over minibatches
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(yb)

            # Forward
            # linear part: w0 + sum_j W[j, xb[:,j]]
            linear = w0 + np.sum(W[np.arange(d), xb.T], axis=0)   # (B,)
            # interaction part: 0.5 * ( (sum_j V[j, xb[:,j]])^2 - sum_j V[j, xb[:,j]]^2 )
            # sum_j V[j, xb[:,j]] -> (B, K)
            V_sum = np.sum(V[np.arange(d), xb.T], axis=0)          # (B, K)
            # sum_j V[j, xb[:,j]]^2 -> (B, K)
            V_sq_sum = np.sum(V[np.arange(d), xb.T] ** 2, axis=0)  # (B, K)
            inter = 0.5 * np.sum(V_sum ** 2 - V_sq_sum, axis=1)    # (B,)
            logits = linear + inter                                 # (B,)

            # Sigmoid and loss gradient
            p = 1.0 / (1.0 + np.exp(-logits))
            g = p - yb                                             # (B,)

            # Gradients
            grad_w0 = np.mean(g)
            # grad_W: for each sample, for each feature j, add g to W[j, xb[i,j]]
            grad_W = np.zeros_like(W)
            for j in range(d):
                np.add.at(grad_W[j], xb[:, j], g)
            grad_W /= B
            grad_W += L2 * W

            # grad_V: for each sample, for each feature j, add g * (V_sum[i] - V[j, xb[i,j]]) to V[j, xb[i,j]]
            grad_V = np.zeros_like(V)
            for j in range(d):
                # V_sum[i] - V[j, xb[i,j]]  -> (B, K)
                diff = V_sum - V[j, xb[:, j]]
                # multiply by g[:, None]
                scaled = diff * g[:, None]
                np.add.at(grad_V[j], xb[:, j], scaled)
            grad_V /= B
            grad_V += L2 * V

            # Adam update
            t += 1
            # w0
            m_w0 = 0.9 * m_w0 + 0.1 * grad_w0
            v_w0 = 0.999 * v_w0 + 0.001 * grad_w0 * grad_w0
            m_hat = m_w0 / (1 - 0.9 ** t)
            v_hat = v_w0 / (1 - 0.999 ** t)
            w0 -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

            # W
            m_W = 0.9 * m_W + 0.1 * grad_W
            v_W = 0.999 * v_W + 0.001 * grad_W * grad_W
            m_hat_W = m_W / (1 - 0.9 ** t)
            v_hat_W = v_W / (1 - 0.999 ** t)
            W -= LR * m_hat_W / (np.sqrt(v_hat_W) + 1e-8)

            # V
            m_V = 0.9 * m_V + 0.1 * grad_V
            v_V = 0.999 * v_V + 0.001 * grad_V * grad_V
            m_hat_V = m_V / (1 - 0.9 ** t)
            v_hat_V = v_V / (1 - 0.999 ** t)
            V -= LR * m_hat_V / (np.sqrt(v_hat_V) + 1e-8)

    # Write weights
    magic = 0x464D4C31  # "FM1"
    header = struct.pack("<4i", magic, d, K, C)
    # w0, W flat, V flat
    buf = header
    buf += struct.pack("<f", w0)
    buf += W.astype("<f4").tobytes()
    buf += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(buf)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for binary label tasks.
 * ./infer weights.bin in.rec N
 * Input record: d bytes (feature values 0..255). Output: one byte class (0 or 1). */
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
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D4C31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || K <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(wb + 16);
    float w0 = *p++;                       // w0
    const float *W = p; p += d * 256;      // W[d*256]
    const float *V = p;                    // V[d*256*K]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float V_sum[32];  // K <= 32, we use K=8
    unsigned char best;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear term
        float linear = w0;
        for (int j = 0; j < d; j++) linear += W[j * 256 + xi[j]];

        // Interaction term
        memset(V_sum, 0, K * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *v = V + (j * 256 + xi[j]) * K;
            for (int kk = 0; kk < K; kk++) V_sum[kk] += v[kk];
        }
        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) inter += V_sum[kk] * V_sum[kk];
        float sq_sum = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *v = V + (j * 256 + xi[j]) * K;
            for (int kk = 0; kk < K; kk++) sq_sum += v[kk] * v[kk];
        }
        inter = 0.5f * (inter - sq_sum);

        float logit = linear + inter;
        best = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```