```hypothesis
Family: label-cnn (1D convolution over byte embeddings with global max pooling).
Why: Character-level language modeling benefits from local n-gram features of varying lengths; a small CNN captures these efficiently with shared filters, outperforming fixed-order n-grams (like Kneser-Ney) on longer contexts while remaining extremely fast at inference (only embeddings, convolution, pooling, and a linear layer). The 16-byte context is ideal for kernel sizes 3-5.
Failure signal: If dev accuracy is below 0.5157 (label-kn) or inference cost exceeds label-linear (7359 Ir/item), the architecture is too heavy or underfit.
```

```python
"""label-cnn: 1D CNN over byte embeddings with global max pooling for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: embed(256->E), conv1d(E->OC, kernel=K, pad=K//2), ReLU, global max pool, linear(OC->C).
Hyperparameters chosen on last 20% of train.in (tuning split), then trained on all train."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on validation split)
E = 32          # embedding dimension
K = 3           # kernel size
OC = 64         # output channels
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
PATIENCE = 5    # early stopping on tuning split

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]  # 16
    N = X_bytes.shape[0]

    # Split: last 20% for tuning (by file order)
    split = int(0.8 * N)
    X_tr, X_val = X_bytes[:split], X_bytes[split:]
    y_tr, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embedding: 256 x E
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    # Conv weights: OC x E x K
    W_conv = (rng.normal(0, math.sqrt(2.0 / (E * K)), (OC, E, K))).astype(np.float32)
    b_conv = np.zeros(OC, dtype=np.float32)
    # Linear: C x OC
    W_lin = (rng.normal(0, math.sqrt(2.0 / OC), (C, OC))).astype(np.float32)
    b_lin = np.zeros(C, dtype=np.float32)

    params = [emb, W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward(X, training=True):
        # X: (B, d) uint8
        B = X.shape[0]
        # Embedding lookup
        x_emb = emb[X]  # (B, d, E)
        # Conv1d with padding = K//2
        pad = K // 2
        x_pad = np.pad(x_emb, ((0,0), (pad,pad), (0,0)), mode='constant')  # (B, d+2*pad, E)
        # Convolution: for each position i in 0..d-1, sum over k=0..K-1
        # We'll use im2col for simplicity (small sizes)
        out_conv = np.zeros((B, d, OC), dtype=np.float32)
        for i in range(d):
            window = x_pad[:, i:i+K, :]  # (B, K, E)
            # (B, K, E) @ (E, K, OC) -> (B, OC) but we need to sum over K and E
            # Actually: for each output channel o: sum_{k,e} window[:,k,e] * W_conv[o,e,k]
            # We can do: (B, K*E) @ (K*E, OC)
            window_flat = window.reshape(B, -1)
            W_flat = W_conv.reshape(OC, -1).T  # (K*E, OC)
            out_conv[:, i, :] = window_flat @ W_flat + b_conv
        # ReLU
        h = np.maximum(out_conv, 0)
        # Global max pooling over sequence length (axis=1)
        pooled = h.max(axis=1)  # (B, OC)
        # Linear
        logits = pooled @ W_lin.T + b_lin  # (B, C)
        return logits, pooled, h, out_conv, x_emb, x_pad

    def softmax_cross_entropy(logits, y):
        # logits: (B, C), y: (B,)
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
        # Gradient of loss w.r.t logits
        grad = probs.copy()
        grad[np.arange(len(y)), y] -= 1.0
        grad /= len(y)
        return loss, grad.astype(np.float32)

    def backward(grad_logits, pooled, h, out_conv, x_emb, x_pad, X):
        B = X.shape[0]
        # Linear gradient
        grad_W_lin = grad_logits.T @ pooled  # (C, OC)
        grad_b_lin = grad_logits.sum(axis=0)  # (C,)
        grad_pooled = grad_logits @ W_lin  # (B, OC)

        # Max pooling gradient: route gradient to max positions
        grad_h = np.zeros_like(h)
        max_idx = h.argmax(axis=1)  # (B, OC)
        for b in range(B):
            for o in range(OC):
                grad_h[b, max_idx[b, o], o] = grad_pooled[b, o]

        # ReLU gradient
        grad_out_conv = grad_h * (out_conv > 0)

        # Conv gradient
        grad_W_conv = np.zeros_like(W_conv)
        grad_b_conv = grad_out_conv.sum(axis=(0,1))  # (OC,)
        grad_x_pad = np.zeros_like(x_pad)

        for i in range(d):
            window = x_pad[:, i:i+K, :]  # (B, K, E)
            grad_out_i = grad_out_conv[:, i, :]  # (B, OC)
            # grad_W_conv[o, e, k] += sum_b grad_out_i[b, o] * window[b, k, e]
            # We can accumulate using einsum or loops (small sizes)
            for o in range(OC):
                for k in range(K):
                    for e in range(E):
                        grad_W_conv[o, e, k] += np.sum(grad_out_i[:, o] * window[:, k, e])
            # grad_x_pad[:, i:i+K, :] += grad_out_i[:, :, None, None] * W_conv[None, :, :, :]  # (B, OC) * (OC, E, K) -> (B, K, E)
            # Instead: for each b, k, e: sum_o grad_out_i[b, o] * W_conv[o, e, k]
            for b in range(B):
                for k in range(K):
                    for e in range(E):
                        grad_x_pad[b, i+k, e] += np.sum(grad_out_i[b, :] * W_conv[:, e, k])

        # Embedding gradient: only for positions used (remove padding)
        grad_x_emb = grad_x_pad[:, pad:pad+d, :]  # (B, d, E)
        grad_emb = np.zeros_like(emb)
        # Scatter-add: for each batch and position, add grad_x_emb to emb[X[b, pos]]
        for b in range(B):
            for pos in range(d):
                grad_emb[X[b, pos]] += grad_x_emb[b, pos]

        # Add L2 regularization gradients
        grad_emb += L2 * emb
        grad_W_conv += L2 * W_conv
        grad_W_lin += L2 * W_lin

        return [grad_emb, grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

    # Training loop with early stopping on validation
    best_val_acc = -1
    best_params = None
    patience_counter = 0

    for epoch in range(EPOCHS):
        # Shuffle training data
        order = rng.permutation(len(X_tr))
        X_tr_shuf, y_tr_shuf = X_tr[order], y_tr[order]

        for s in range(0, len(X_tr), BATCH):
            X_batch = X_tr_shuf[s:s+BATCH]
            y_batch = y_tr_shuf[s:s+BATCH]
            logits, pooled, h, out_conv, x_emb, x_pad = forward(X_batch)
            loss, grad_logits = softmax_cross_entropy(logits, y_batch)
            grads = backward(grad_logits, pooled, h, out_conv, x_emb, x_pad, X_batch)

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Validation accuracy
        val_logits, _, _, _, _, _ = forward(X_val, training=False)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                break

    # Retrain on full dataset with best hyperparameters (using best_params as initialization)
    # We'll just do a few more epochs on full data starting from best_params
    params = best_params
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(10):  # few epochs on full data
        order = rng.permutation(N)
        X_shuf, y_shuf = X_bytes[order], y[order]
        for s in range(0, N, BATCH):
            X_batch = X_shuf[s:s+BATCH]
            y_batch = y_shuf[s:s+BATCH]
            logits, pooled, h, out_conv, x_emb, x_pad = forward(X_batch)
            loss, grad_logits = softmax_cross_entropy(logits, y_batch)
            grads = backward(grad_logits, pooled, h, out_conv, x_emb, x_pad, X_batch)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    emb, W_conv, b_conv, W_lin, b_lin = params

    # Write weights.bin
    # Format: magic(4), d, E, K, OC, C (6 int32)
    # Then: emb[256][E], W_conv[OC][E][K], b_conv[OC], W_lin[C][OC], b_lin[C] all float32 little-endian
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<6i", magic, d, E, K, OC, C)
    # Flatten in order
    emb_flat = emb.astype("<f4").tobytes()
    W_conv_flat = W_conv.astype("<f4").tobytes()
    b_conv_flat = b_conv.astype("<f4").tobytes()
    W_lin_flat = W_lin.astype("<f4").tobytes()
    b_lin_flat = b_lin.astype("<f4").tobytes()
    out = header + emb_flat + W_conv_flat + b_conv_flat + W_lin_flat + b_lin_flat
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (d=16). Output record: 1 byte (class index 0..64).
 * Weights format: magic 0x434E4E31, int32 d, E, K, OC, C; then float32 arrays:
 *   emb[256][E], W_conv[OC][E][K], b_conv[OC], W_lin[C][OC], b_lin[C] */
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
    int d = hd[1], E = hd[2], K = hd[3], OC = hd[4], C = hd[5];
    if (d != 16 || C != 65 || E <= 0 || K <= 0 || OC <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    int pad = K / 2;
    long expected = 24L
        + 256L * E
        + (long)OC * E * K
        + OC
        + (long)C * OC
        + C;
    expected *= 4; /* float32 bytes */
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *W_conv = emb + 256L * E;
    const float *b_conv = W_conv + (long)OC * E * K;
    const float *W_lin = b_conv + OC;
    const float *b_lin = W_lin + (long)C * OC;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    /* Buffers */
    float *x_emb = malloc(sizeof(float) * d * E);          /* (d, E) */
    float *x_pad = malloc(sizeof(float) * (d + 2*pad) * E);/* (d+2*pad, E) */
    float *out_conv = malloc(sizeof(float) * d * OC);      /* (d, OC) */
    float *h = malloc(sizeof(float) * d * OC);             /* (d, OC) */
    float *pooled = malloc(sizeof(float) * OC);            /* (OC) */
    float *logits = malloc(sizeof(float) * C);             /* (C) */

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Embedding lookup */
        for (int p = 0; p < d; p++) {
            const float *e = emb + (long)xi[p] * E;
            memcpy(x_emb + (long)p * E, e, sizeof(float) * E);
        }

        /* Padding */
        memset(x_pad, 0, sizeof(float) * (d + 2*pad) * E);
        for (int p = 0; p < d; p++) {
            memcpy(x_pad + (long)(p + pad) * E, x_emb + (long)p * E, sizeof(float) * E);
        }

        /* Conv1d */
        for (int p = 0; p < d; p++) {
            for (int o = 0; o < OC; o++) {
                float sum = b_conv[o];
                for (int kk = 0; kk < K; kk++) {
                    const float *w = W_conv + ((long)o * E + 0) * K + kk; /* stride: OC x E x K */
                    const float *in = x_pad + (long)(p + kk) * E;
                    for (int e = 0; e < E; e++) {
                        sum += in[e] * w[e * K];
                    }
                }
                out_conv[(long)p * OC + o] = sum;
            }
        }

        /* ReLU + global max pooling */
        for (int o = 0; o < OC; o++) pooled[o] = -1e30f;
        for (int p = 0; p < d; p++) {
            for (int o = 0; o < OC; o++) {
                float val = out_conv[(long)p * OC + o];
                h[(long)p * OC + o] = val > 0 ? val : 0;
                if (h[(long)p * OC + o] > pooled[o]) pooled[o] = h[(long)p * OC + o];
            }
        }

        /* Linear */
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            const float *w = W_lin + (long)c * OC;
            for (int o = 0; o < OC; o++) sum += pooled[o] * w[o];
            logits[c] = sum;
        }

        /* Argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```