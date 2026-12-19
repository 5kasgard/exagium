```hypothesis
Family: label-conv1d (1D convolutional network with shared byte embeddings, global max pooling, and linear classifier).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a small 1D CNN can capture better than a linear model on independent bytes. The shared embedding reduces parameters and the global max pooling provides translation invariance for spike position.
Failure signal: Dev accuracy ≤ label-linear (≈ baseline) or inference cost > 2× label-linear.
```

```python
"""label-conv1d: 1D CNN with shared byte embeddings, global max pooling, linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 42), single thread, numpy only.
Weight format: magic 0x31564E43 ('CNV1'), int32 d,E,K,F,C; float32 emb[256*E], conv_w[F*K*E], conv_b[F], lin_w[F*C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
E = 8          # embedding dimension
F = 16         # number of filters
K = 3          # kernel size
C = 2          # classes (fixed by task)
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
SEED = 42

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Xavier initialization
    def xavier(fan_in, fan_out):
        return rng.uniform(-1, 1, (fan_in, fan_out)).astype(np.float32) * math.sqrt(6.0 / (fan_in + fan_out))

    emb = xavier(256, E)                        # (256, E)
    conv_w = xavier(K * E, F).reshape(K, E, F)  # (K, E, F)
    conv_b = np.zeros(F, np.float32)
    lin_w = xavier(F, C)                        # (F, C)
    lin_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, lin_w, lin_b]
    param_names = ["emb", "conv_w", "conv_b", "lin_w", "lin_b"]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Pre-allocate arrays for forward pass (max batch size)
    max_batch = BATCH
    # For each batch we will allocate dynamically; but we can reuse buffers.
    # We'll implement a training step function.

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            bs = len(idx)
            xb = X[idx]          # (bs, 64)
            yb = y[idx]          # (bs,)

            # ---------- Forward ----------
            # Embedding lookup
            emb_x = emb[xb]                   # (bs, 64, E)
            # Convolution + ReLU + max pooling
            pooled = np.full((bs, F), -np.inf, np.float32)
            argmax_pos = np.zeros((bs, F), np.int32)
            conv_out = np.zeros((bs, 64 - K + 1, F), np.float32)  # store for backward
            for p in range(64 - K + 1):
                window = emb_x[:, p:p+K, :].reshape(bs, K * E)      # (bs, K*E)
                out = window @ conv_w.reshape(K * E, F) + conv_b    # (bs, F)
                conv_out[:, p, :] = out
                relu = np.maximum(out, 0)
                # update max pooling
                mask = relu > pooled
                pooled[mask] = relu[mask]
                argmax_pos[mask] = p

            # Linear
            scores = pooled @ lin_w + lin_b          # (bs, C)
            # Softmax cross-entropy
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            d_scores = probs / bs                     # (bs, C)

            # ---------- Backward ----------
            # Linear gradients
            d_lin_w = pooled.T @ d_scores             # (F, C)
            d_lin_b = d_scores.sum(axis=0)            # (C,)
            d_pooled = d_scores @ lin_w.T             # (bs, F)

            # Max pooling + ReLU gradients
            d_conv = np.zeros_like(conv_out)          # (bs, 62, F)
            for i in range(bs):
                for f in range(F):
                    pos = argmax_pos[i, f]
                    d_conv[i, pos, f] = d_pooled[i, f]
            d_conv *= (conv_out > 0)                  # ReLU mask

            # Convolution gradients
            d_conv_b = d_conv.sum(axis=(0, 1))        # (F,)
            d_conv_w = np.zeros((K * E, F), np.float32)
            for p in range(64 - K + 1):
                window = emb_x[:, p:p+K, :].reshape(bs, K * E)  # (bs, K*E)
                d_conv_w += window.T @ d_conv[:, p, :]          # (K*E, F)
            d_conv_w = d_conv_w.reshape(K, E, F)

            # Embedding gradients
            d_emb_x = np.zeros_like(emb_x)            # (bs, 64, E)
            for p in range(64 - K + 1):
                d_window = d_conv[:, p, :] @ conv_w.reshape(K * E, F).T  # (bs, K*E)
                d_window = d_window.reshape(bs, K, E)
                d_emb_x[:, p:p+K, :] += d_window

            # Accumulate embedding gradient
            d_emb = np.zeros_like(emb)
            for b in range(bs):
                for t in range(64):
                    idx_byte = xb[b, t]
                    d_emb[idx_byte] += d_emb_x[b, t, :]

            # L2 regularization gradients (only weights, not biases)
            d_emb += L2 * emb
            d_conv_w += L2 * conv_w
            d_lin_w += L2 * lin_w

            grads = [d_emb, d_conv_w, d_conv_b, d_lin_w, d_lin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # ---------- Write weights ----------
    # Flatten in order: emb (256*E), conv_w (F*K*E), conv_b (F), lin_w (F*C), lin_b (C)
    # Note: conv_w is stored as (F, K, E) in the file? We'll store as (F, K, E) contiguous.
    # Our conv_w is (K, E, F). Transpose to (F, K, E).
    conv_w_out = conv_w.transpose(2, 0, 1).astype(np.float32)  # (F, K, E)
    lin_w_out = lin_w.astype(np.float32)                       # (F, C)

    magic = 0x31564E43  # 'CNV1' little-endian
    header = struct.pack("<6i", magic, d, E, K, F, C)
    body = (
        emb.astype("<f4").tobytes() +
        conv_w_out.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        lin_w_out.astype("<f4").tobytes() +
        lin_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: 1 byte class (0/1). */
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
    if (nw < 24 || hd[0] != 0x31564E43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], F = hd[4], C = hd[5];
    if (d != 64 || C != 2 || E <= 0 || F <= 0 || K <= 0) { fprintf(stderr, "bad dims\n"); return 3; }

    // Expected floats: emb(256*E) + conv_w(F*K*E) + conv_b(F) + lin_w(F*C) + lin_b(C)
    long expected_floats = 256L * E + (long)F * K * E + F + (long)F * C + C;
    long expected_bytes = 24 + 4 * expected_floats;
    if (nw != expected_bytes) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected_bytes); return 3; }

    const float *ptr = (const float *)(hd + 6);  // after 6 int32
    const float *emb = ptr; ptr += 256 * E;
    const float *conv_w = ptr; ptr += (long)F * K * E;
    const float *conv_b = ptr; ptr += F;
    const float *lin_w = ptr; ptr += (long)F * C;
    const float *lin_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_x = malloc(sizeof(float) * 64 * E);
    float *pooled = malloc(sizeof(float) * F);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < 64; t++) {
            const float *e = emb + xi[t] * E;
            memcpy(emb_x + t * E, e, E * sizeof(float));
        }

        // Convolution + ReLU + global max pooling
        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int p = 0; p <= 64 - K; p++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *w = conv_w + ((f * K + kk) * E);
                    const float *ex = emb_x + (p + kk) * E;
                    for (int e = 0; e < E; e++) sum += ex[e] * w[e];
                }
                if (sum > 0) {
                    if (sum > max_val) max_val = sum;
                } else {
                    if (0 > max_val) max_val = 0;
                }
            }
            pooled[f] = max_val;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float s = lin_b[c];
            for (int f = 0; f < F; f++) s += pooled[f] * lin_w[f * C + c];
            scores[c] = s;
        }

        // Argmax
        unsigned char best = 0;
        if (scores[1] > scores[0]) best = 1;
        put_rec(stdout, &best, 1);
    }

    free(emb_x); free(pooled); free(scores);
    if (x) free(x);
    free(hd);
    return 0;
}
```