```hypothesis
The anomalies (spike, level shift, frequency change) are local temporal patterns in the 64‑sample windows. A linear model on per‑position z‑scored bytes cannot capture these local interactions. A tiny 1D CNN with positional embeddings, a kernel of 3, 16 filters, ReLU, global average pooling, and a linear head will learn shift‑invariant detectors for these patterns while staying extremely small. If dev accuracy does not exceed label‑linear by ≥0.5 pp, the hypothesis fails.
```

```python
"""label-cnn1d: tiny 1D CNN with positional byte embeddings for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Architecture hyper‑parameters (fixed, no tuning split needed for this task)
E = 8          # embedding dimension per byte
K = 3          # convolution kernel size
F = 16         # number of filters
SEED = 1
LR = 3e-3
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
    d = X.shape[1]          # 64
    C = card["classes"]     # 2
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters
    # embed: [d, 256, E]
    embed = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / (256 * E))).astype(np.float32)
    # conv_weight: [F, K, E]
    conv_w = (rng.uniform(-1, 1, (F, K, E)) * math.sqrt(6.0 / (K * E))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # linear: [F, C]
    lin_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [embed, conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Pre‑compute flattened indices for embedding lookup
    # For each position j and byte value b, the embedding vector is embed[j, b]
    # We'll do the lookup by gathering during forward pass.

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    L = d - K + 1  # sequence length after convolution (62)

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]           # [B, d]
            yb = y[idx]           # [B]
            B = len(yb)

            # ---- Forward ----
            # Embedding lookup: [B, d, E]
            emb = embed[np.arange(d)[None, :], xb]   # fancy indexing: [d] -> [B, d, E]

            # Convolution: [B, L, F]
            # For each filter f, each position p, dot(conv_w[f], emb[:, p:p+K])
            # We'll implement as matrix multiply for speed.
            # Reshape emb to [B, L, K*E] by sliding window
            # Use stride tricks? Simpler: loop over K (K=3 small)
            conv_in = np.zeros((B, L, K * E), np.float32)
            for k in range(K):
                conv_in[:, :, k*E:(k+1)*E] = emb[:, k:k+L, :]
            conv_in = conv_in.reshape(B * L, K * E)
            conv_w_flat = conv_w.reshape(F, K * E)
            conv_out = conv_in @ conv_w_flat.T + conv_b   # [B*L, F]
            conv_out = conv_out.reshape(B, L, F)
            relu_out = np.maximum(conv_out, 0)

            # Global average pooling: [B, F]
            pool = relu_out.mean(axis=1)

            # Linear: [B, C]
            logits = pool @ lin_w + lin_b

            # Softmax cross‑entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_logits = probs / B   # [B, C]

            # ---- Backward ----
            # Linear
            grad_lin_w = pool.T @ grad_logits + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ lin_w.T   # [B, F]

            # Pooling (average)
            grad_relu = grad_pool[:, None, :] / L   # [B, L, F]

            # ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Convolution
            grad_conv_flat = grad_conv.reshape(B * L, F)
            grad_conv_w_flat = grad_conv_flat.T @ conv_in + L2 * conv_w_flat
            grad_conv_b = grad_conv_flat.sum(axis=0)
            grad_conv_in = grad_conv_flat @ conv_w_flat   # [B*L, K*E]
            grad_conv_in = grad_conv_in.reshape(B, L, K, E)

            # Embedding
            grad_emb = np.zeros_like(emb)
            for k in range(K):
                grad_emb[:, k:k+L, :] += grad_conv_in[:, :, k, :]

            # Accumulate embedding gradients (scatter add)
            # grad_emb is [B, d, E], we need to add to embed[d, 256, E] at positions (j, xb[:,j])
            grad_embed = np.zeros_like(embed)
            for j in range(d):
                # xb[:,j] gives byte values for position j across batch
                # grad_emb[:,j,:] is [B, E]
                np.add.at(grad_embed[j], xb[:, j], grad_emb[:, j, :])
            grad_embed += L2 * embed

            # Adam update
            grads = [grad_embed, grad_conv_w_flat.reshape(F, K, E), grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # ---- Export weights ----
    # Magic: 0x434E4E31 ("CNN1")
    # Header: d, E, K, F, C (int32 each)
    # Then floats in order: embed[d*256*E], conv_w[F*K*E], conv_b[F], lin_w[F*C], lin_b[C]
    header = struct.pack("<5i", 0x434E4E31, d, E, K, F, C)
    blob = (header +
            embed.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weight format (little-endian):
 *   int32 magic=0x434E4E31, d, E, K, F, C
 *   float embed[d][256][E]
 *   float conv_w[F][K][E]
 *   float conv_b[F]
 *   float lin_w[F][C]
 *   float lin_b[C] */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], F = hd[4], C = hd[5];
    if (d != 64 || E != 8 || K != 3 || F != 16 || C != 2) { fprintf(stderr, "unexpected arch\n"); return 3; }
    long L = d - K + 1;               // 62
    size_t embed_sz = (size_t)d * 256 * E;
    size_t conv_w_sz = (size_t)F * K * E;
    size_t conv_b_sz = F;
    size_t lin_w_sz = (size_t)F * C;
    size_t lin_b_sz = C;
    size_t total_floats = embed_sz + conv_w_sz + conv_b_sz + lin_w_sz + lin_b_sz;
    if (nw != 24 + (long)total_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = (const float *)(hd + 6);
    const float *conv_w = embed + embed_sz;
    const float *conv_b = conv_w + conv_w_sz;
    const float *lin_w = conv_b + conv_b_sz;
    const float *lin_b = lin_w + lin_w_sz;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *emb = malloc(sizeof(float) * d * E);      // [d, E]
    float *conv_in = malloc(sizeof(float) * L * K * E); // [L, K*E]
    float *conv_out = malloc(sizeof(float) * L * F);    // [L, F]
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *src = embed + ((size_t)j * 256 + xi[j]) * E;
            memcpy(emb + (size_t)j * E, src, E * sizeof(float));
        }

        // Convolution input: sliding windows
        for (int p = 0; p < L; p++) {
            for (int kk = 0; kk < K; kk++) {
                memcpy(conv_in + ((size_t)p * K + kk) * E, emb + ((size_t)(p + kk) * E), E * sizeof(float));
            }
        }

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + (size_t)f * K * E;
            float b = conv_b[f];
            for (int p = 0; p < L; p++) {
                float sum = b;
                const float *in = conv_in + (size_t)p * K * E;
                for (int kk = 0; kk < K * E; kk++) sum += in[kk] * w[kk];
                conv_out[(size_t)p * F + f] = sum > 0 ? sum : 0;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int p = 0; p < L; p++) sum += conv_out[(size_t)p * F + f];
            pool[f] = sum / L;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * lin_w[(size_t)f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```