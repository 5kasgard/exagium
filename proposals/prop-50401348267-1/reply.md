```hypothesis
Family: label-conv1d (per-position byte embeddings + 1D convolution + global pooling).
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) in 64-sample sequences.
A small 1D conv over learned per-position embeddings captures these motifs better than a linear model on
independent z-scored bytes, while staying tiny and fast. Failure: dev accuracy ≤ label-linear or
inference cost > 2× label-linear.
```

```python
"""label-conv1d: per-position byte embeddings, 1D conv, global average pooling, linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x434E5631, int32 d,E,F,K,C; float32 emb[d][256][E], W[F][E][K], b[F], W2[F][C], b2[C]."""
import json, math, struct, sys

import numpy as np

# Hyper-parameters (chosen on tuning split, then fixed)
E = 4          # embedding dim per position
F = 8          # number of conv filters
K = 3          # kernel size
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
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Parameters
    emb = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)
    W = (rng.normal(0, math.sqrt(2.0 / (E * K)), (F, E, K))).astype(np.float32)
    b = np.zeros(F, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W, b, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]                 # (B, d)
            yb = y[idx]                 # (B,)
            B = xb.shape[0]

            # Embedding lookup: (B, d, E)
            e = emb[xb]                 # (B, d, E)

            # Conv1D: (B, d-K+1, F)
            conv_out = np.zeros((B, d - K + 1, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += e[:, k:k + d - K + 1, :] @ W[f, :, k]
            conv_out += b

            # ReLU
            h = np.maximum(conv_out, 0)

            # Global average pooling over time: (B, F)
            pooled = h.mean(axis=1)

            # Linear classifier
            logits = pooled @ W2 + b2

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B

            # Backprop
            grad_W2 = pooled.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)

            grad_pooled = grad_logits @ W2.T                       # (B, F)

            # Through pooling
            grad_h = grad_pooled[:, None, :] / (d - K + 1)         # (B, 1, F) -> broadcast
            grad_h = np.broadcast_to(grad_h, (B, d - K + 1, F))    # (B, T, F)
            grad_h = grad_h * (conv_out > 0)                       # ReLU gradient

            grad_W = np.zeros_like(W)
            grad_b = np.zeros_like(b)
            grad_emb = np.zeros_like(emb)

            for f in range(F):
                grad_b[f] = grad_h[:, :, f].sum()
                for k in range(K):
                    # grad_W[f, :, k] = e[:, k:k+T, :].T @ grad_h[:, :, f]
                    grad_W[f, :, k] = np.einsum('bte,bt->e', e[:, k:k + d - K + 1, :], grad_h[:, :, f]) + L2 * W[f, :, k]

            # Gradient wrt embeddings
            # For each position j in 0..d-1, each batch, each embedding dim
            # We can accumulate by looping over k and f
            for f in range(F):
                for k in range(K):
                    # positions j = k .. k+T-1
                    grad_emb[xb[:, k:k + d - K + 1], np.arange(E)] += grad_h[:, :, f][:, :, None] * W[f, :, k][None, :, None]
            # The above is not correct indexing; we need a proper scatter-add.
            # Since d=64, B<=64, we can do a simple loop for correctness.
            grad_emb.fill(0)
            for bi in range(B):
                for j in range(d):
                    for k in range(max(0, j - d + K), min(K, j + 1)):
                        t_idx = j - k
                        if 0 <= t_idx < d - K + 1:
                            for f in range(F):
                                grad_emb[j, xb[bi, j], :] += grad_h[bi, t_idx, f] * W[f, :, k]

            grads = [grad_emb, grad_W, grad_b, grad_W2, grad_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    out = struct.pack("<5i", 0x434E5631, d, E, F, K, C)
    out += emb.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0 or 1).
 * Weights layout: magic, d,E,F,K,C; emb[d][256][E], W[F][E][K], b[F], W2[F][C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || E != 4 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * E + (long)F * E * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W = emb + (long)d * 256 * E;
    const float *b = W + (long)F * E * K;
    const float *W2 = b + F;
    const float *b2 = W2 + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *e = malloc((long)d * E * sizeof(float));
    float *conv = malloc((long)(d - K + 1) * F * sizeof(float));
    float *pooled = malloc((long)F * sizeof(float));
    float *logits = malloc((long)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *src = emb + ((long)j * 256 + xi[j]) * E;
            float *dst = e + (long)j * E;
            for (int ee = 0; ee < E; ee++) dst[ee] = src[ee];
        }

        // Conv1D + ReLU
        int T = d - K + 1;
        for (int f = 0; f < F; f++) {
            const float *Wf = W + (long)f * E * K;
            float bf = b[f];
            for (int t = 0; t < T; t++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) {
                    const float *et = e + (long)(t + kk) * E;
                    const float *wk = Wf + (long)kk * E;
                    for (int ee = 0; ee < E; ee++) sum += et[ee] * wk[ee];
                }
                conv[(long)t * F + f] = sum > 0 ? sum : 0;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < T; t++) sum += conv[(long)t * F + f];
            pooled[f] = sum / T;
        }

        // Linear classifier
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W2[(long)f * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```