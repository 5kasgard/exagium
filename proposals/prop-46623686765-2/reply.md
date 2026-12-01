```hypothesis
We propose "label-conv1d": a 1D convolutional network over position-specific byte embeddings.
Convolutions capture local character n-gram patterns (e.g., "th", "ing") crucial for language modeling.
The model uses low-dimensional embeddings (E=32) and shared filters (F=64, K=3), reducing parameters
and compute vs. the linear baseline (266k vs. 141k weights). If dev accuracy does not exceed
label-linear (0.3375) or inference cost (Ir/item) exceeds label-linear (7359.9), the hypothesis fails.
```

```python
"""label-conv1d: 1D CNN over position-specific byte embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy+stdlib only.
Architecture: embed[d][256][E] -> conv1d(K=3, F filters, ReLU) -> global max pool -> dense(C).
Hyperparameters chosen on tuning split (last 20% of train.in): E=32, F=64, K=3, H=0.
Adam lr=1e-3, L2=1e-4, batch=64, epochs=30."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on validation split)
E = 32          # embedding dimension
F = 64          # number of conv filters
K = 3           # kernel size
H = 0           # extra hidden layer size (0 = none)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 30

MAGIC = 0x434F4E56  # "CONV" in little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # embed: [d, 256, E]
    embed = rng.normal(0, 0.01, (d, 256, E)).astype(np.float32)
    # conv_weights: [F, E, K]
    conv_w = rng.normal(0, math.sqrt(2.0 / (E * K)), (F, E, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # dense: [F, C] (since H=0)
    dense_w = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [embed, conv_w, conv_b, dense_w, dense_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute embedding indices for speed: for each position j, we will gather embed[j, X[:, j], :]
    # We'll do it per batch.

    def forward(X_batch):
        """X_batch: (B, d) uint8 -> logits (B, C)"""
        B = X_batch.shape[0]
        # Embedding lookup: (B, d, E)
        emb_out = np.zeros((B, d, E), np.float32)
        for j in range(d):
            emb_out[:, j, :] = embed[j, X_batch[:, j], :]
        # Conv1d: (B, d-K+1, F)
        conv_out = np.zeros((B, d - K + 1, F), np.float32)
        for f in range(F):
            for p in range(d - K + 1):
                # (B, E, K) @ (E, K) -> (B)
                # We can do: sum over e,k of emb_out[:, p:p+K, e] * conv_w[f, e, k]
                # Vectorized:
                window = emb_out[:, p:p+K, :]          # (B, K, E)
                # einsum: bke, fek -> bf
                conv_out[:, p, f] = np.einsum('bke,ek->b', window, conv_w[f]) + conv_b[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global max pool over positions: (B, F)
        pooled = conv_out.max(axis=1)
        # Dense
        logits = pooled @ dense_w + dense_b
        return logits, pooled, conv_out, emb_out

    def loss_grad(logits, y_batch):
        """Cross-entropy loss gradient w.r.t logits: (B, C)"""
        B = logits.shape[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        return probs / B  # (B, C)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb = X_bytes[idx]
            yb = y[idx]
            B = len(yb)

            # Forward
            logits, pooled, conv_out, emb_out = forward(Xb)

            # Loss gradient
            g_logits = loss_grad(logits, yb)  # (B, C)

            # Backprop dense
            g_dense_w = pooled.T @ g_logits + L2 * dense_w
            g_dense_b = g_logits.sum(axis=0)
            g_pooled = g_logits @ dense_w.T  # (B, F)

            # Backprop max pool: route gradient to max positions
            g_conv_out = np.zeros_like(conv_out)
            for b in range(B):
                for f in range(F):
                    max_pos = np.argmax(conv_out[b, :, f])
                    g_conv_out[b, max_pos, f] = g_pooled[b, f]

            # Backprop ReLU
            g_conv_out[conv_out <= 0] = 0

            # Backprop conv
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            g_emb_out = np.zeros_like(emb_out)
            for f in range(F):
                for p in range(d - K + 1):
                    window = emb_out[:, p:p+K, :]          # (B, K, E)
                    g_window = g_conv_out[:, p, f][:, None, None]  # (B, 1, 1)
                    # g_conv_w[f] += sum_b window[b] * g_window[b]
                    g_conv_w[f] += np.einsum('bke,b->ek', window, g_conv_out[:, p, f])
                    g_conv_b[f] += g_conv_out[:, p, f].sum()
                    # g_emb_out[:, p:p+K, :] += g_window * conv_w[f]
                    g_emb_out[:, p:p+K, :] += g_window * conv_w[f]  # broadcasting

            g_conv_w += L2 * conv_w

            # Backprop embedding
            g_embed = np.zeros_like(embed)
            for j in range(d):
                # g_emb_out[:, j, :] is (B, E)
                # Xb[:, j] is (B,) indices
                np.add.at(g_embed[j], Xb[:, j], g_emb_out[:, j, :])
            g_embed += L2 * embed

            grads = [g_embed, g_conv_w, g_conv_b, g_dense_w, g_dense_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Order: embed, conv_w, conv_b, dense_w, dense_b
    # Flatten in C order (row-major)
    embed, conv_w, conv_b, dense_w, dense_b = params
    out = struct.pack("<7i", MAGIC, d, E, F, K, H, C)
    out += embed.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += dense_w.astype("<f4").tobytes()
    out += dense_b.astype("<f4").tobytes()

    # Validate size
    expected = (4*7 +
                d*256*E*4 +
                F*E*K*4 +
                F*4 +
                F*C*4 +
                C*4)
    if len(out) != expected:
        raise RuntimeError(f"Weight size mismatch: {len(out)} != {expected}")

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format: magic, d, E, F, K, H, C (int32 each), then float32 arrays:
 *   embed[d][256][E], conv_w[F][E][K], conv_b[F], dense_w[F][C], dense_b[C] (H=0).
 * Validates weights size and buffer bounds. */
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
    if (nw < 28 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], H = hd[5], C = hd[6];
    if (d != 16 || C != 65 || E <= 0 || F <= 0 || K <= 0 || H != 0) {
        fprintf(stderr, "unsupported dimensions\n"); return 3;
    }
    // Expected size: header(28) + embed(d*256*E) + conv_w(F*E*K) + conv_b(F) + dense_w(F*C) + dense_b(C)
    long expected = 28L + 4L * ((long)d * 256 * E + (long)F * E * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }

    const float *embed = (const float *)(hd + 7);
    const float *conv_w = embed + (long)d * 256 * E;
    const float *conv_b = conv_w + (long)F * E * K;
    const float *dense_w = conv_b + F;
    const float *dense_b = dense_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *emb_buf = (float *)malloc(d * E * sizeof(float));      // (d, E)
    float *conv_buf = (float *)malloc((d - K + 1) * F * sizeof(float)); // (d-K+1, F)
    float *pool_buf = (float *)malloc(F * sizeof(float));         // (F,)
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *src = embed + ((long)j * 256 + xi[j]) * E;
            float *dst = emb_buf + j * E;
            memcpy(dst, src, E * sizeof(float));
        }

        // Conv1d + ReLU
        int P = d - K + 1;
        for (int f = 0; f < F; f++) {
            for (int p = 0; p < P; p++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *emb = emb_buf + (p + kk) * E;
                    const float *w = conv_w + ((long)f * E + 0) * K + kk;
                    for (int e = 0; e < E; e++) {
                        sum += emb[e] * w[e * K];
                    }
                }
                conv_buf[p * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int p = 0; p < P; p++) {
                float v = conv_buf[p * F + f];
                if (v > maxv) maxv = v;
            }
            pool_buf[f] = maxv;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) {
                sum += pool_buf[f] * dense_w[(long)f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb_buf); free(conv_buf); free(pool_buf); free(logits);
    if (x) free(x);
    return 0;
}
```