```hypothesis
Family: label-fm (factorization machine with 8-dimensional embeddings).
Why: Adult has mixed categorical/ordinal features; FM captures pairwise interactions cheaply (O(d*k)) and often beats linear models on tabular data.
Failure: If dev accuracy <= label-linear (0.8524) or inference cost exceeds label-mlp16 (2325 Ir/item).
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: int32 magic 0x464D4C31, d, k, C; float32 bias, W[d][256], V[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100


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
    assert C == 2, "Only binary classification supported"
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Parameters
    bias = np.float32(0.0)
    W = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            linear = bias + np.sum(W[np.arange(d), xb.T], axis=0)  # (B,)
            V_batch = V[np.arange(d), xb.T, :]                     # (d, B, K)
            s = V_batch.sum(axis=0)                                # (B, K)
            s2 = (V_batch ** 2).sum(axis=0)                        # (B, K)
            inter = 0.5 * np.sum(s * s - s2, axis=1)               # (B,)
            logits = linear + inter                                 # (B,)

            # Binary cross-entropy gradient wrt logits
            p = 1.0 / (1.0 + np.exp(-logits))
            grad_logits = (p - yb).astype(np.float32) / B          # (B,)

            # Gradients
            g_bias = np.float32(grad_logits.sum())
            g_W = np.zeros_like(W)
            g_V = np.zeros_like(V)

            # Linear weight gradients
            for j in range(d):
                vals = xb[:, j]
                np.add.at(g_W[j], vals, grad_logits)

            # Embedding gradients
            # For each factor f: d/dV_{j,v,f} = grad_logits * (s_{i,f} - V_{j,v,f})
            for f in range(K):
                s_f = s[:, f]                     # (B,)
                for j in range(d):
                    vals = xb[:, j]
                    # g_V[j, v, f] += sum_i grad_logits[i] * (s_f[i] - V[j, v, f])
                    # = sum_i grad_logits[i] * s_f[i] - V[j, v, f] * sum_i grad_logits[i]
                    # We can compute per-value sums
                    # sum_i grad_logits[i] * s_f[i] for each value v
                    # We'll do a loop over batch for simplicity (B small)
                    # But we can vectorize with np.add.at
                    # First term: for each i, add grad_logits[i] * s_f[i] to g_V[j, vals[i], f]
                    np.add.at(g_V[j, :, f], vals, grad_logits * s_f)
                    # Second term: subtract V[j, vals[i], f] * grad_logits[i]
                    # This is - V[j, v, f] * sum_i grad_logits[i] for each v
                    # We can compute sum_grad per value
                    sum_grad = np.zeros(256, dtype=np.float32)
                    np.add.at(sum_grad, vals, grad_logits)
                    g_V[j, :, f] -= V[j, :, f] * sum_grad

            # Add L2 regularization
            g_W += L2 * W
            g_V += L2 * V

            # Adam update
            t += 1
            # bias
            m_bias = 0.9 * m_bias + 0.1 * g_bias
            v_bias = 0.999 * v_bias + 0.001 * g_bias * g_bias
            m_hat = m_bias / (1 - 0.9 ** t)
            v_hat = v_bias / (1 - 0.999 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

            # W
            m_W = 0.9 * m_W + 0.1 * g_W
            v_W = 0.999 * v_W + 0.001 * g_W * g_W
            m_hat_W = m_W / (1 - 0.9 ** t)
            v_hat_W = v_W / (1 - 0.999 ** t)
            W -= LR * m_hat_W / (np.sqrt(v_hat_W) + 1e-8)

            # V
            m_V = 0.9 * m_V + 0.1 * g_V
            v_V = 0.999 * v_V + 0.001 * g_V * g_V
            m_hat_V = m_V / (1 - 0.9 ** t)
            v_hat_V = v_V / (1 - 0.999 ** t)
            V -= LR * m_hat_V / (np.sqrt(v_hat_V) + 1e-8)

    # Write weights
    magic = 0x464D4C31  # "FML1"
    out = struct.pack("<4i", magic, d, K, C)
    out += np.array([bias], dtype="<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label-fm: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class (0 or 1). */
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
    if (C != 2 || K < 1 || d < 1) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *W = p + 1;
    const float *V = W + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = malloc(sizeof(float) * K);
    float *s2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = bias;
        for (int f = 0; f < K; f++) { s[f] = 0.0f; s2[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            linear += W[(long)j * 256 + v];
            const float *Vjv = V + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = Vjv[f];
                s[f] += val;
                s2[f] += val * val;
            }
        }

        float inter = 0.0f;
        for (int f = 0; f < K; f++) inter += 0.5f * (s[f] * s[f] - s2[f]);
        float logit = linear + inter;

        unsigned char cls = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```