```hypothesis
Family: label-conv1d — a tiny 1D CNN with shared byte embeddings, one convolutional layer (kernel 5, 16 filters), global max-pooling, and a linear head.  
Why: Anomalies (spike, level shift, frequency change) are local or global temporal patterns; a 1D CNN captures translation-invariant features better than a linear model on per-position embeddings.  
Failure signal: dev accuracy ≤ label-linear (≈0.90) or inference > 2× label-linear cycles.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters chosen on the tuning split (last 20% of train.in)
SEED = 2027
E = 8          # embedding dimension
K = 5          # kernel size
F = 16         # number of filters
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Tuning split: last 20% by file order
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.normal(0, 0.1, (256, E))).astype(np.float32)
    W_conv = (rng.normal(0, math.sqrt(2.0 / (K * E)), (F, K * E))).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_fc = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [emb, W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Xb, training=True):
        B = Xb.shape[0]
        # Embedding: (B, d, E)
        Z = emb[Xb]                       # (B, d, E)
        # Im2col for convolution
        col = np.lib.stride_tricks.sliding_window_view(Z, K, axis=1)  # (B, d-K+1, K, E)
        col = col.reshape(B, d - K + 1, K * E)                        # (B, L, K*E)
        # Convolution + ReLU
        conv_out = col @ W_conv.T + b_conv   # (B, L, F)
        conv_out = np.maximum(conv_out, 0)
        # Global max pooling
        pool_out = conv_out.max(axis=1)      # (B, F)
        pool_idx = conv_out.argmax(axis=1)   # (B, F)
        # Linear
        logits = pool_out @ W_fc + b_fc      # (B, C)
        if training:
            return logits, (Z, col, conv_out, pool_idx, pool_out)
        return logits

    def loss_grad(logits, yb):
        B = logits.shape[0]
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return probs / B

    def backward(cache, grad_logits):
        Z, col, conv_out, pool_idx, pool_out = cache
        B = Z.shape[0]
        # Linear gradients
        grad_W_fc = pool_out.T @ grad_logits
        grad_b_fc = grad_logits.sum(axis=0)
        grad_pool = grad_logits @ W_fc.T

        # Max pooling gradients
        grad_conv = np.zeros_like(conv_out)
        for f in range(F):
            grad_conv[np.arange(B), pool_idx[:, f], f] = grad_pool[:, f]

        # ReLU gradients
        grad_conv *= (conv_out > 0)

        # Convolution gradients
        grad_W_conv = grad_conv.transpose(0, 2, 1).reshape(B * F, -1).T @ col.reshape(B * (d - K + 1), K * E)
        grad_W_conv = grad_W_conv.T.reshape(F, K * E)
        grad_b_conv = grad_conv.sum(axis=(0, 1))
        grad_col = grad_conv @ W_conv

        # Embedding gradients (scatter-add)
        grad_emb = np.zeros_like(emb)
        # grad_col shape (B, L, K*E) -> need to add to Z gradients
        grad_Z = np.zeros_like(Z)
        # For each position in the window, add the corresponding slice of grad_col
        for k in range(K):
            grad_Z[:, k:k + (d - K + 1), :] += grad_col[:, :, k * E:(k + 1) * E]
        # Now scatter to embedding
        np.add.at(grad_emb, Xb, grad_Z.reshape(-1, E))

        return [grad_emb, grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]

    t = 0
    best_val = 0.0
    best_params = None

    for epoch in range(EPOCHS):
        order = rng.permutation(split)
        for s in range(0, split, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            logits, cache = forward(Xb)
            grad_logits = loss_grad(logits, yb)
            grads = backward(cache, grad_logits)

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8) + LR * L2 * p

        # Validation
        val_logits = forward(X_val, training=False)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]

    # Retrain on full data with best params (optional, but we just keep best_params)
    emb, W_conv, b_conv, W_fc, b_fc = best_params

    # Write weights.bin
    # Magic "CNV1" = 0x434E5631, d, E, K, F, C
    header = struct.pack("<6i", 0x434E5631, d, E, K, F, C)
    body = (emb.astype("<f4").tobytes() +
            W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() +
            b_fc.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 24 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], F = hd[4], C = hd[5];
    long expected = 24L + 4L * (256L * E + F * K * E + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *W_conv = emb + 256L * E;
    const float *b_conv = W_conv + (long)F * K * E;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *col = malloc(sizeof(float) * (d - K + 1) * K * E);
    float *conv_out = malloc(sizeof(float) * (d - K + 1) * F);
    float *pool_out = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup + im2col
        for (int t = 0; t < d - K + 1; t++) {
            for (int kk = 0; kk < K; kk++) {
                const float *e = emb + (long)xi[t + kk] * E;
                float *dst = col + ((long)t * K + kk) * E;
                memcpy(dst, e, E * sizeof(float));
            }
        }

        // Convolution + ReLU
        for (int t = 0; t < d - K + 1; t++) {
            for (int f = 0; f < F; f++) {
                float sum = b_conv[f];
                const float *w = W_conv + (long)f * K * E;
                const float *c = col + (long)t * K * E;
                for (int kk = 0; kk < K * E; kk++) sum += c[kk] * w[kk];
                conv_out[(long)t * F + f] = sum > 0 ? sum : 0;
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int t = 0; t < d - K + 1; t++) {
                float v = conv_out[(long)t * F + f];
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * W_fc[(long)f * C + c];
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