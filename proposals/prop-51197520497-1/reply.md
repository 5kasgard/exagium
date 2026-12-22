```hypothesis
Family: label-conv1d (1D convolutional network on per-byte embeddings with global max pooling).
Why: Anomalies are local temporal patterns (spikes, edges, frequency changes) in sinusoidal signals. A 1D conv with kernel 3 can detect such patterns, while global max pooling aggregates evidence across time. Per-byte embeddings capture quantization non-linearities. This should outperform linear per-position models (label-linear) by modeling local interactions, at modest compute cost (few hundred multiply-adds per item).
Failure: If dev accuracy <= label-linear baseline, or if inference cost exceeds 2x label-linear.
```

```python
"""label-conv1d: 1D conv on per-position byte embeddings + global max pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weight format: magic 0x434F4E31, int32 d,E,K,F,C; float32 emb[d][256][E], conv_w[K][E][F], conv_b[F], cls_w[F][C], cls_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
E = 16          # embedding dim per byte
K = 3           # conv kernel size
F = 32          # conv filters / pooled features
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 30
VALID_FRAC = 0.2  # last 20% for validation (not used for final training, but for early stopping if desired)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def logsumexp(x, axis=1, keepdims=True):
    m = np.max(x, axis=axis, keepdims=keepdims)
    return m + np.log(np.sum(np.exp(x - m), axis=axis, keepdims=keepdims))

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    # Load all training data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Use all data for training (hyperparameters fixed after tuning)
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # embeddings: (d, 256, E)
    emb = rng.normal(0, 0.01, (d, 256, E)).astype(np.float32)
    # conv weights: (K, E, F)
    conv_w = rng.normal(0, math.sqrt(2.0 / (K * E)), (K, E, F)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # classifier: (F, C)
    cls_w = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    cls_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, cls_w, cls_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute one-hot indices for embedding lookup? We'll do direct indexing in loop.
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            # Embedding lookup: (B, d, E)
            x_emb = np.zeros((B, d, E), np.float32)
            for j in range(d):
                x_emb[:, j, :] = emb[j, xb[:, j], :]

            # Conv valid: (B, d-K+1, F)
            P = d - K + 1
            conv_out = np.zeros((B, P, F), np.float32)
            for p in range(P):
                # x_emb[:, p:p+K, :] shape (B, K, E)
                # conv_w shape (K, E, F)
                conv_out[:, p, :] = np.einsum('bke,kef->bf', x_emb[:, p:p+K, :], conv_w) + conv_b

            # ReLU
            conv_relu = np.maximum(conv_out, 0)

            # Global max pooling over time, and record argmax for backward
            pooled = np.max(conv_relu, axis=1)          # (B, F)
            argmax = np.argmax(conv_relu, axis=1)       # (B, F)

            # Classifier
            logits = pooled @ cls_w + cls_b             # (B, C)

            # Loss and gradient on logits
            log_probs = logits - logsumexp(logits, axis=1, keepdims=True)
            loss = -log_probs[np.arange(B), yb].mean()
            # L2 regularization
            l2_loss = L2 * (np.sum(emb**2) + np.sum(conv_w**2) + np.sum(cls_w**2))
            loss += l2_loss

            # Backward
            dlogits = np.exp(log_probs)                 # (B, C) softmax
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            # Classifier grads
            dcls_w = pooled.T @ dlogits + 2 * L2 * cls_w
            dcls_b = dlogits.sum(axis=0)

            # Pooled grads
            dpooled = dlogits @ cls_w.T                 # (B, F)

            # Max pool backward
            dconv_relu = np.zeros_like(conv_relu)
            for b in range(B):
                for f in range(F):
                    dconv_relu[b, argmax[b, f], f] = dpooled[b, f]

            # ReLU backward
            dconv_out = dconv_relu * (conv_out > 0)

            # Conv backward: gradients for conv_w, conv_b, and x_emb
            dconv_w = np.zeros_like(conv_w)
            dconv_b = np.zeros_like(conv_b)
            dx_emb = np.zeros_like(x_emb)

            for p in range(P):
                # dconv_out[:, p, :] shape (B, F)
                # x_emb[:, p:p+K, :] shape (B, K, E)
                # dconv_w += sum_b x_emb[b, p:p+K, :].T @ dconv_out[b, p, :]  -> (K, E, F)
                dconv_w += np.einsum('bke,bf->kef', x_emb[:, p:p+K, :], dconv_out[:, p, :])
                dconv_b += dconv_out[:, p, :].sum(axis=0)
                # dx_emb for this patch
                dx_emb[:, p:p+K, :] += np.einsum('bf,kef->bke', dconv_out[:, p, :], conv_w)

            # Embedding gradients: accumulate per position
            demb = np.zeros_like(emb)
            for j in range(d):
                # dx_emb[:, j, :] shape (B, E)
                # xb[:, j] gives byte indices
                # We need to scatter-add dx_emb[:, j, :] into demb[j, xb[:, j], :]
                # Since B is small, we can loop over batch
                for b in range(B):
                    demb[j, xb[b, j], :] += dx_emb[b, j, :]
            demb += 2 * L2 * emb

            # Adam update
            grads = [demb, dconv_w, dconv_b, dcls_w, dcls_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # After training, save weights
    # Flatten in order: emb, conv_w, conv_b, cls_w, cls_b
    # emb: (d, 256, E) -> row-major
    # conv_w: (K, E, F)
    # conv_b: (F,)
    # cls_w: (F, C)
    # cls_b: (C,)
    magic = 0x434F4E31  # 'CON1'
    header = struct.pack("<5i", magic, d, E, K, F, C)
    # Wait: 5 ints? magic, d, E, K, F, C -> 6 ints. Let's do 6.
    header = struct.pack("<6i", magic, d, E, K, F, C)
    body = (
        emb.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        cls_w.astype("<f4").tobytes() +
        cls_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: 1 byte class (0 or 1).
 * Weight format: magic 0x434F4E31, int32 d,E,K,F,C; float32 emb[d][256][E], conv_w[K][E][F], conv_b[F], cls_w[F][C], cls_b[C]. */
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
    if (nw < 24 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], F = hd[4], C = hd[5];
    if (d != 64 || C != 2 || E <= 0 || K <= 0 || F <= 0) { fprintf(stderr, "bad weight dims\n"); return 3; }
    long expected = 24
        + 4L * d * 256 * E
        + 4L * K * E * F
        + 4L * F
        + 4L * F * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + (long)d * 256 * E;
    const float *conv_b = conv_w + (long)K * E * F;
    const float *cls_w = conv_b + F;
    const float *cls_b = cls_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int P = d - K + 1;

    // Allocate buffers
    float *x_emb = (float *)malloc((size_t)d * E * sizeof(float));
    float *conv_out = (float *)malloc((size_t)P * F * sizeof(float));
    float *pooled = (float *)malloc((size_t)F * sizeof(float));
    float *logits = (float *)malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *src = emb + ((long)j * 256 + xi[j]) * E;
            float *dst = x_emb + (long)j * E;
            memcpy(dst, src, (size_t)E * sizeof(float));
        }

        // Conv + ReLU
        for (int p = 0; p < P; p++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *e = x_emb + (long)(p + kk) * E;
                    const float *w = conv_w + ((long)kk * E + 0) * F + f; // stride F for last dim? Wait layout: conv_w[K][E][F] -> index (kk, e, f) = kk*E*F + e*F + f
                    // Actually we stored as (K, E, F) row-major: so for fixed kk, e, the F values are contiguous.
                    // So w = conv_w + (kk * E * F) + (e * F) + f
                    for (int e = 0; e < E; e++) {
                        sum += e[e] * w[e * F];
                    }
                }
                conv_out[(long)p * F + f] = sum > 0 ? sum : 0;
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int p = 0; p < P; p++) {
                float v = conv_out[(long)p * F + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        // Classifier
        for (int c = 0; c < C; c++) {
            float sum = cls_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * cls_w[(long)f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_emb); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```