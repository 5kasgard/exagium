```hypothesis
Family: label-fm (Factorization Machine with per-feature-value embeddings).
Why: Adult is tabular with mixed ordinal/categorical features; FMs capture pairwise interactions efficiently (O(d*K) per example) and are strong on sparse/tabular data. Using K=8 embeddings per feature-value (14*256*(8+1) ≈ 32k params) adds interaction modeling on top of linear terms, should beat label-linear (0.8524) while keeping inference fast (≈1.5k Ir/item).
Failure: If dev accuracy ≤0.8524 or Ir/item >2000, the model is not an improvement.
```

```python
"""Factorization Machine family for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Exports: int32 magic 0x464D3100, d, K, C; float32 w0, W_lin[d*256], V[d*256*K] (row-major)."""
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
    C = card["classes"]
    assert C == 2, "FM binary only"
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Parameters: w0 (scalar), W_lin[d,256], V[d,256,K]
    w0 = np.float32(0.0)
    W_lin = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    m_W, v_W = np.zeros_like(W_lin), np.zeros_like(W_lin)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)

    n = X.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Linear part: w0 + sum_i W_lin[i, xb[:,i]]
            lin = np.full(B, w0, dtype=np.float32)
            for i in range(d):
                lin += W_lin[i, xb[:, i]]

            # FM interaction part: 0.5 * sum_k ( (sum_i V[i,xi,k])^2 - sum_i V[i,xi,k]^2 )
            sum_V = np.zeros((B, K), dtype=np.float32)
            sum_V2 = np.zeros((B, K), dtype=np.float32)
            for i in range(d):
                v_i = V[i, xb[:, i]]      # (B, K)
                sum_V += v_i
                sum_V2 += v_i * v_i
            inter = 0.5 * np.sum(sum_V * sum_V - sum_V2, axis=1)   # (B,)

            scores = lin + inter          # (B,)
            # Sigmoid for class 1
            p1 = 1.0 / (1.0 + np.exp(-scores))
            # Gradient of binary cross-entropy: p1 - y
            grad = (p1 - yb).astype(np.float32)   # (B,)

            # Gradients
            gw0 = grad.mean()
            gW = np.zeros_like(W_lin)
            gV = np.zeros_like(V)

            for i in range(d):
                xi = xb[:, i]
                gW[i, xi] += grad
                # For V: grad * (sum_V[:,k] - V[i,xi,k])
                v_i = V[i, xi]               # (B, K)
                factor = grad[:, None] * (sum_V - v_i)   # (B, K)
                for k in range(K):
                    gV[i, xi, k] += factor[:, k]

            # L2 regularization
            gW += L2 * W_lin
            gV += L2 * V

            # Adam updates
            t += 1
            # w0
            m_w0 = 0.9 * m_w0 + 0.1 * gw0
            v_w0 = 0.999 * v_w0 + 0.001 * gw0 * gw0
            w0 -= LR * (m_w0 / (1 - 0.9 ** t)) / (np.sqrt(v_w0 / (1 - 0.999 ** t)) + 1e-8)
            # W_lin
            m_W = 0.9 * m_W + 0.1 * gW
            v_W = 0.999 * v_W + 0.001 * gW * gW
            W_lin -= LR * (m_W / (1 - 0.9 ** t)) / (np.sqrt(v_W / (1 - 0.999 ** t)) + 1e-8)
            # V
            m_V = 0.9 * m_V + 0.1 * gV
            v_V = 0.999 * v_V + 0.001 * gV * gV
            V -= LR * (m_V / (1 - 0.9 ** t)) / (np.sqrt(v_V / (1 - 0.999 ** t)) + 1e-8)

    # Write weights
    magic = 0x464D3100  # "FM1\0"
    expected = 16 + 4 * (1 + d * 256 + d * 256 * K)
    out = struct.pack("<4i", magic, d, K, C)
    out += np.array([w0], dtype="<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    assert len(out) == expected, f"size mismatch {len(out)} vs {expected}"
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for binary label tasks.
 * ./infer weights.bin in.rec N
 * Input record: d bytes. Output: one byte (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d < 1 || K < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * (1L + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *W_lin = p + 1;
    const float *V = W_lin + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_V = malloc(sizeof(float) * K);
    float *sum_V2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin = w0;
        for (int j = 0; j < K; j++) { sum_V[j] = 0.0f; sum_V2[j] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            lin += W_lin[(long)j * 256 + v];
            const float *v_ptr = V + ((long)j * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) {
                float val = v_ptr[kk];
                sum_V[kk] += val;
                sum_V2[kk] += val * val;
            }
        }

        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            float sv = sum_V[kk];
            inter += 0.5f * (sv * sv - sum_V2[kk]);
        }

        float score = lin + inter;
        float p1 = 1.0f / (1.0f + expf(-score));
        unsigned char pred = (p1 > 0.5f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```