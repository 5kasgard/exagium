```hypothesis
Family: label-conv1d (embedding + 1D convolution + global max pooling + linear).
Why: The input is a 16-byte sequence; local patterns (n-grams) matter for next-char prediction. A small CNN captures position interactions more efficiently than a linear model on one-hot encodings, with fewer parameters and lower inference cost. Embeddings reduce input dimensionality from 4096 to 512.
Failure indicator: Dev accuracy ≤ 0.3375 (label-linear) or inference cost > label-linear.
```

```python
"""label-conv1d: Embedding + 1D CNN + global max pooling + linear for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x434F4E56, d, E, F, C, K; then float32 arrays:
emb[256*E], conv_w[F*E*K], conv_b[F], out_w[F*C], out_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
E = 32          # embedding dimension
F = 32          # number of conv filters
K = 3           # kernel size (odd, symmetric padding)
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 30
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    assert d == 16 and C == 65

    rng = np.random.default_rng(SEED)
    n = X.shape[0]

    # Parameters
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    conv_w = (rng.normal(0, math.sqrt(2.0 / (E * K)), (F, E * K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    out_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    out_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, out_w, out_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Precompute padding indices for convolution
    pad = K // 2
    # For each output position i (0..d-1), we need indices i-pad .. i+pad, clamped to [0, d-1]
    conv_idx = np.zeros((d, K), dtype=np.int32)
    for i in range(d):
        for k in range(K):
            idx = i - pad + k
            conv_idx[i, k] = max(0, min(d - 1, idx))

    def forward_batch(x_batch):
        # x_batch: (B, d) uint8
        B = x_batch.shape[0]
        # Embedding lookup: (B, d, E)
        x_emb = emb[x_batch]  # (B, d, E)
        # Convolution: for each position, gather K embeddings, flatten, matmul
        # We'll do im2col style: (B, d, K*E)
        col = x_emb[:, conv_idx, :].reshape(B, d, K * E)  # (B, d, K*E)
        # conv: (B, d, F)
        conv_out = col @ conv_w.T + conv_b  # (B, d, F)
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global max pooling over positions: (B, F)
        pooled = conv_out.max(axis=1)
        # Output linear: (B, C)
        logits = pooled @ out_w + out_b
        return logits, pooled, conv_out, col, x_emb

    def loss_and_grad(logits, y_batch):
        B = logits.shape[0]
        # Softmax cross-entropy
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        # Gradient on logits
        grad_logits = probs
        grad_logits[np.arange(B), y_batch] -= 1.0
        grad_logits /= B
        return loss, grad_logits

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        epoch_loss = 0.0
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, pooled, conv_out, col, x_emb = forward_batch(xb)
            loss, grad_logits = loss_and_grad(logits, yb)
            epoch_loss += loss * len(yb)

            # Backprop
            # grad_out_w = pooled.T @ grad_logits  (F, C)
            # grad_out_b = grad_logits.sum(0)
            grad_out_w = pooled.T @ grad_logits
            grad_out_b = grad_logits.sum(axis=0)

            # grad_pooled = grad_logits @ out_w.T  (B, F)
            grad_pooled = grad_logits @ out_w.T

            # grad_conv_out: only where conv_out > 0 and where max was taken
            # We need to route grad_pooled back to the max positions.
            # For each batch and filter, find argmax over positions.
            max_pos = conv_out.argmax(axis=1)  # (B, F)
            grad_conv_out = np.zeros_like(conv_out)
            for b in range(grad_conv_out.shape[0]):
                for f in range(F):
                    grad_conv_out[b, max_pos[b, f], f] = grad_pooled[b, f]

            # ReLU gradient
            grad_conv_out[conv_out <= 0] = 0.0

            # grad_conv_w = grad_conv_out.reshape(B*d, F).T @ col.reshape(B*d, K*E)  (F, K*E)
            grad_conv_w = grad_conv_out.reshape(-1, F).T @ col.reshape(-1, K * E)
            grad_conv_b = grad_conv_out.sum(axis=(0, 1))

            # grad_col = grad_conv_out.reshape(B*d, F) @ conv_w  (B*d, K*E)
            grad_col = grad_conv_out.reshape(-1, F) @ conv_w

            # grad_x_emb: scatter grad_col back to embedding positions
            grad_x_emb = np.zeros_like(x_emb)
            # col = x_emb[:, conv_idx, :].reshape(B, d, K*E)
            # We need to add grad_col[:, k*E:(k+1)*E] to grad_x_emb[:, conv_idx[:, k], :]
            # This is a bit tricky; we can loop over k (K is small=3)
            grad_col_reshaped = grad_col.reshape(B, d, K, E)
            for k in range(K):
                positions = conv_idx[:, k]  # (d,)
                # For each batch, add to those positions
                # We can use np.add.at
                for b in range(B):
                    np.add.at(grad_x_emb[b], positions, grad_col_reshaped[b, :, k, :])

            # grad_emb: accumulate over batch and positions
            grad_emb = np.zeros_like(emb)
            # xb shape (B, d), grad_x_emb (B, d, E)
            # We can loop over batch and positions, but vectorized:
            # Flatten batch and positions: (B*d,) indices, (B*d, E) grads
            np.add.at(grad_emb, xb.ravel(), grad_x_emb.reshape(-1, E))

            # Add L2 regularization gradients
            grad_emb += L2 * emb
            grad_conv_w += L2 * conv_w
            grad_out_w += L2 * out_w

            grads = [grad_emb, grad_conv_w, grad_conv_b, grad_out_w, grad_out_b]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        epoch_loss /= n
        # Optional: print progress
        # print(f"epoch {epoch+1}: loss={epoch_loss:.4f}", file=sys.stderr)

    # Write weights
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<6i", magic, d, E, F, C, K)
    # Order: emb, conv_w, conv_b, out_w, out_b
    arrays = [emb, conv_w, conv_b, out_w, out_b]
    body = b"".join(arr.astype("<f4").tobytes() for arr in arrays)
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format: magic 0x434F4E56, d, E, F, C, K (all int32).
 * Then float32 arrays: emb[256*E], conv_w[F*E*K], conv_b[F], out_w[F*C], out_b[C]. */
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
    if (nw < 24 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], C = hd[4], K = hd[5];
    if (d != 16 || C != 65 || K != 3 || E <= 0 || F <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected_floats = 256L * E + F * E * K + F + F * C + C;
    if (nw != 24 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256 * E;
    const float *conv_b = conv_w + F * E * K;
    const float *out_w = conv_b + F;
    const float *out_b = out_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    // Temporary buffers
    float *x_emb = (float *)malloc(d * E * sizeof(float));
    float *conv_out = (float *)malloc(d * F * sizeof(float));
    float *pooled = (float *)malloc(F * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    int pad = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int p = 0; p < d; p++) {
            const float *e = emb + xi[p] * E;
            memcpy(x_emb + p * E, e, E * sizeof(float));
        }

        // Convolution with padding
        for (int p = 0; p < d; p++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = p - pad + kk;
                    if (idx < 0) idx = 0;
                    else if (idx >= d) idx = d - 1;
                    const float *w = conv_w + f * (E * K) + kk * E;
                    const float *e = x_emb + idx * E;
                    for (int ee = 0; ee < E; ee++) sum += e[ee] * w[ee];
                }
                conv_out[p * F + f] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int p = 0; p < d; p++) {
                float v = conv_out[p * F + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        // Output linear
        for (int c = 0; c < C; c++) {
            float sum = out_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * out_w[f * C + c];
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