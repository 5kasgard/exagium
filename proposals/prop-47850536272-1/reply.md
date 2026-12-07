```hypothesis
Family: label-charcnn (1D CNN over byte embeddings with global max pooling).  
Why: Character-level CNNs capture local n-gram statistics efficiently and generalize better than fixed-order n-grams; global max pooling summarizes the most salient features across the 16-byte context.  
Failure signal: If dev accuracy ≤ 0.5157 (label‑kn) or inference cost exceeds label‑kn’s, the hypothesis is falsified.
```

```python
"""label-charcnn: 1D CNN over byte embeddings with global max pooling.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: embed(256→E), conv1d(K=3, F filters, ReLU), max-over-time, linear(F→C).
Exported as float32: magic 0x434E4E31, d, E, F, K, C; embed[256*E], conv_w[F*K*E], conv_b[F], fc_w[F*C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
E = 32          # embedding dimension
F = 64          # number of filters
K = 3           # kernel size
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 20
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
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    embed = rng.normal(0, 0.01, (256, E)).astype(np.float32)
    conv_w = rng.normal(0, math.sqrt(2.0 / (E * K)), (F, K, E)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / F), (C, F)).astype(np.float32)  # (C, F) for x @ fc_w.T
    fc_b = np.zeros(C, np.float32)

    params = [embed, conv_w, conv_b, fc_w, fc_b]
    param_names = ["embed", "conv_w", "conv_b", "fc_w", "fc_b"]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute one-hot for embedding gradient accumulation? We'll use indexing.
    # For speed, we'll implement forward/backward with loops over batch but vectorized over time/filters.
    pad = K // 2  # 1

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # ----- Forward -----
            # Embedding: (B, d, E)
            x_emb = embed[xb]    # (B, d, E)

            # Pad: (B, d+2*pad, E)
            x_pad = np.pad(x_emb, ((0,0), (pad,pad), (0,0)), mode='constant')

            # Conv1d: (B, d, F)
            conv_out = np.zeros((B, d, F), np.float32)
            for i in range(d):
                window = x_pad[:, i:i+K, :]          # (B, K, E)
                # (B, K, E) @ (F, K, E)^T -> (B, F) but we need sum over K,E
                # Use einsum: bij, fje -> bfe? Actually window (B,K,E), conv_w (F,K,E) -> (B,F)
                conv_out[:, i, :] = np.einsum('bke,fke->bf', window, conv_w) + conv_b

            # ReLU
            relu_out = np.maximum(conv_out, 0)

            # Max over time: (B, F), and argmax indices
            pool_out = np.max(relu_out, axis=1)
            argmax_idx = np.argmax(relu_out, axis=1)   # (B, F)

            # Linear: logits (B, C)
            logits = pool_out @ fc_w.T + fc_b          # (B, C)

            # Softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()

            # ----- Backward -----
            # dlogits (B, C)
            dlogits = probs.copy()
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            # fc_w, fc_b
            dfc_w = dlogits.T @ pool_out               # (C, F)
            dfc_b = dlogits.sum(axis=0)                # (C,)
            dpool = dlogits @ fc_w                     # (B, F)

            # Max pooling backward
            drelu = np.zeros_like(relu_out)
            for b in range(B):
                for f in range(F):
                    drelu[b, argmax_idx[b, f], f] = dpool[b, f]

            # ReLU backward
            dconv = drelu * (conv_out > 0)

            # Conv backward
            dembed = np.zeros_like(x_emb)
            dconv_w = np.zeros_like(conv_w)
            dconv_b = np.zeros_like(conv_b)
            for i in range(d):
                window = x_pad[:, i:i+K, :]          # (B, K, E)
                # dconv[:, i, :] is (B, F)
                dc = dconv[:, i, :]                  # (B, F)
                # dconv_w: sum over B of dc[b, f] * window[b, k, e]
                # (B, F) x (B, K, E) -> (F, K, E)
                dconv_w += np.einsum('bf,bke->fke', dc, window)
                dconv_b += dc.sum(axis=0)
                # dembed contribution: for each b, f, k, e: dc[b,f] * conv_w[f,k,e] -> dembed[b, i+k-pad, e]
                # We can accumulate into dembed via einsum on padded then slice? Simpler: loop over k
                for k in range(K):
                    pos = i + k - pad
                    if 0 <= pos < d:
                        # dc (B,F) @ conv_w[f,k,e] -> (B, E)
                        dembed[:, pos, :] += dc @ conv_w[:, k, :]

            # Embedding backward: accumulate gradients for each byte value
            dembed_flat = dembed.reshape(-1, E)
            xb_flat = xb.reshape(-1)
            # Use np.add.at for unbuffered accumulation
            dembed_grad = np.zeros_like(embed)
            np.add.at(dembed_grad, xb_flat, dembed_flat)

            # L2 regularization gradients
            grads = [dembed_grad, dconv_w, dconv_b, dfc_w, dfc_b]
            for i, p in enumerate(params):
                grads[i] += L2 * p

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # ----- Export weights -----
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<6i", magic, d, E, F, K, C)
    # Flatten in order: embed, conv_w, conv_b, fc_w, fc_b
    # conv_w is (F, K, E) -> flatten as F*K*E
    # fc_w is (C, F) -> flatten as C*F
    blob = header
    blob += embed.astype("<f4").tobytes()
    blob += conv_w.astype("<f4").tobytes()
    blob += conv_b.astype("<f4").tobytes()
    blob += fc_w.astype("<f4").tobytes()
    blob += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
/* label-charcnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: 1 byte class index.
 * Weight format (little-endian):
 *   int32 magic=0x434E4E31, d, E, F, K, C
 *   float32 embed[256*E]
 *   float32 conv_w[F*K*E]
 *   float32 conv_b[F]
 *   float32 fc_w[C*F]   (row-major: C rows, F cols)
 *   float32 fc_b[C]
 */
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 16 || K != 3 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 24
        + 4L * 256 * E
        + 4L * F * K * E
        + 4L * F
        + 4L * C * F
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *embed = (const float *)(hd + 6);
    const float *conv_w = embed + 256 * E;
    const float *conv_b = conv_w + F * K * E;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(d * E * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    int *argmax_idx = malloc(F * sizeof(int));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < d; t++) {
            const float *e = embed + xi[t] * E;
            memcpy(x_emb + t * E, e, E * sizeof(float));
        }

        // Conv1d with padding=1 (K=3)
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int src = t + kk - 1; // pad=1
                    if (src >= 0 && src < d) {
                        const float *w = conv_w + (f * K + kk) * E;
                        const float *in = x_emb + src * E;
                        for (int e = 0; e < E; e++) sum += in[e] * w[e];
                    }
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Max over time
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            int maxi = 0;
            for (int t = 0; t < d; t++) {
                float v = conv_out[t * F + f];
                if (v > maxv) { maxv = v; maxi = t; }
            }
            pool_out[f] = maxv;
            argmax_idx[f] = maxi; // not used further
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            const float *w = fc_w + c * F;
            for (int f = 0; f < F; f++) sum += pool_out[f] * w[f];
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