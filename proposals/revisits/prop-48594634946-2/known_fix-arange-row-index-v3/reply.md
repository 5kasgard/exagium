```hypothesis
We propose a Factorization Machine (FM) family for tabular classification. FMs model pairwise feature interactions via low-rank embeddings, which are crucial for the Adult dataset where feature combinations (e.g., education+occupation) strongly predict income. With a small embedding size (K=4), the model remains fast at inference (similar to linear) while capturing non-linearities. If the model does not beat label-linear on dev accuracy, it would indicate that the feature interactions are not sufficiently captured by pairwise dot products or that the optimization gets stuck in poor local minima.
```

```python
"""Factorization Machine for tabular classification (label-fm).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic: seed 1, single thread. Uses only stdlib and numpy.
Weights format: int32 magic 0x464D4231, d, K, C; float32 bias[C], W_lin[d*256*C], V[d*256*K*C]."""
import json, math, struct, sys

import numpy as np

K = 4                 # embedding size for pairwise interactions
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-5, 64, 600000, 100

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
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Parameters: bias[C], W_lin[d, 256, C], V[d, 256, K, C]
    bias = np.zeros(C, dtype=np.float32)
    W_lin = (rng.normal(0, 0.01, (d, 256, C))).astype(np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K, C))).astype(np.float32)

    # Adam state
    params = [bias, W_lin, V]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (m, d)
            yb = y[idx]          # (m,)
            mbs = xb.shape[0]

            # Forward pass
            # linear term: (m, C)
            lin = bias + np.sum(W_lin[np.arange(d), xb.T, :], axis=0).T   # (m, C)
            # interaction term
            inter = np.zeros((mbs, C), dtype=np.float32)
            S = np.zeros((mbs, K, C), dtype=np.float32)   # sum_j V
            S2 = np.zeros((mbs, K, C), dtype=np.float32)  # sum_j V^2
            for j in range(d):
                vj = V[j, xb[:, j], :, :]   # (m, K, C)
                S += vj
                S2 += vj * vj
            inter = 0.5 * np.sum(S * S - S2, axis=1)   # (m, C)

            logits = lin + inter                       # (m, C)
            # Softmax cross-entropy
            logits_max = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            # Gradient of loss w.r.t logits
            grad_logits = probs.copy()
            grad_logits[np.arange(mbs), yb] -= 1.0
            grad_logits /= mbs

            # Backward pass
            # bias
            grad_bias = np.sum(grad_logits, axis=0).astype(np.float32)
            # W_lin
            grad_W_lin = np.zeros_like(W_lin)
            for j in range(d):
                grad_W_lin[j, xb[:, j], :] += grad_logits
            # V
            grad_V = np.zeros_like(V)
            # dI/dV = (S - V) * grad_logits[:, None, :]  (broadcast)
            for j in range(d):
                vj = V[j, xb[:, j], :, :]   # (m, K, C)
                # (S - vj) shape (m, K, C), multiply by grad_logits (m, 1, C)
                grad_V[j, xb[:, j], :, :] += (S - vj) * grad_logits[:, None, :]

            # L2 regularization
            grad_W_lin += L2 * W_lin
            grad_V += L2 * V

            # Adam update
            grads = [grad_bias, grad_W_lin, grad_V]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights.bin
    magic = 0x464D4231
    header = struct.pack("<4i", magic, d, K, C)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(bias.astype("<f4").tobytes())
        f.write(W_lin.astype("<f4").tobytes())
        f.write(V.astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (feature indices). Output: one byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x464D4231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64 || d < 1 || d > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16L + 4L * (C + (long)d * 256 * C + (long)d * 256 * K * C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *W_lin = bias + C;
    const float *V = W_lin + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *logits = malloc(sizeof(float) * C);
    float *S = malloc(sizeof(float) * K * C);
    float *S2 = malloc(sizeof(float) * K * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // linear term
        for (int c = 0; c < C; c++) logits[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *w = W_lin + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) logits[c] += w[c];
        }

        // interaction term
        for (int c = 0; c < C; c++) {
            for (int f = 0; f < K; f++) {
                S[f * C + c] = 0.0f;
                S2[f * C + c] = 0.0f;
            }
        }
        for (int j = 0; j < d; j++) {
            const float *v = V + ((long)j * 256 + xi[j]) * K * C;
            for (int c = 0; c < C; c++) {
                for (int f = 0; f < K; f++) {
                    float val = v[f * C + c];
                    S[f * C + c] += val;
                    S2[f * C + c] += val * val;
                }
            }
        }
        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int f = 0; f < K; f++) {
                float s = S[f * C + c];
                inter += s * s - S2[f * C + c];
            }
            logits[c] += 0.5f * inter;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```