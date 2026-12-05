```hypothesis
Family: label-cnn (character-level CNN with global max pooling).  
Why: The task predicts the next character from 16 bytes of context. Kneser-Ney (label-kn) excels by using variable-length histories with sophisticated smoothing. A CNN can learn hierarchical n-gram features of varying lengths (via multiple kernel sizes) and combine them non-linearly, potentially capturing richer patterns than fixed-order n-grams. Global max pooling makes the model invariant to exact position of salient n-grams while preserving the most relevant features.  
Failure signal: If dev accuracy stays below 0.50 or inference cost exceeds label-gbdt (≈130k Ir/item) without accuracy gain, the architecture is not suited for this small-context regime.
```

```python
"""label-cnn: character-level CNN with global max pooling for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: embedding (256 x E) -> 1D conv (F filters, kernel K, ReLU) -> global max pool -> linear (C classes).
Hyperparameters chosen on last 20% of train.in (tuning split), then trained on all data.
Weights format: magic 0x434E4E31, d, E, K, F, C; then float32 arrays in order:
embedding[256][E], conv_w[F][K][E], conv_b[F], fc_w[C][F], fc_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on validation split)
SEED = 1
E = 32          # embedding dimension
K = 5           # kernel size
F = 128         # number of filters
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 30

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    # logits: (N, C), y: (N,)
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)  # gradient w.r.t logits

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]  # 16
    assert d == 16

    # Split: last 20% for tuning (validation), first 80% for training
    n = X_bytes.shape[0]
    val_split = int(0.8 * n)
    X_train, X_val = X_bytes[:val_split], X_bytes[val_split:]
    y_train, y_val = y[:val_split], y[val_split:]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    scale_emb = math.sqrt(3.0 / E)
    embedding = rng.uniform(-scale_emb, scale_emb, (256, E)).astype(np.float32)

    scale_conv = math.sqrt(6.0 / (K * E))
    conv_w = rng.uniform(-scale_conv, scale_conv, (F, K, E)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)

    scale_fc = math.sqrt(6.0 / F)
    fc_w = rng.uniform(-scale_fc, scale_fc, (C, F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [embedding, conv_w, conv_b, fc_w, fc_b]
    param_names = ['embedding', 'conv_w', 'conv_b', 'fc_w', 'fc_b']
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    L = d - K + 1  # conv output length (12)

    def forward(X_batch, store_max_pos=False):
        # X_batch: (N, d) uint8
        N = X_batch.shape[0]
        # Embedding lookup
        emb = embedding[X_batch]  # (N, d, E)
        # Convolution
        conv_out = np.zeros((N, L, F), np.float32)
        max_pos = np.zeros((N, F), np.int32) if store_max_pos else None
        for f in range(F):
            for p in range(L):
                window = emb[:, p:p+K, :]  # (N, K, E)
                # dot product over K,E
                conv_out[:, p, f] = np.sum(window * conv_w[f], axis=(1,2)) + conv_b[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global max pooling
        if store_max_pos:
            max_pos = np.argmax(conv_out, axis=1)  # (N, F)
            pooled = np.take_along_axis(conv_out, max_pos[:, None, :], axis=1).squeeze(1)
        else:
            pooled = np.max(conv_out, axis=1)  # (N, F)
        # Linear
        logits = pooled @ fc_w.T + fc_b  # (N, C)
        return logits, (emb, conv_out, pooled, max_pos)

    def backward(grad_logits, cache):
        emb, conv_out, pooled, max_pos = cache
        N = grad_logits.shape[0]
        # fc gradients
        grad_fc_w = grad_logits.T @ pooled + L2 * fc_w
        grad_fc_b = grad_logits.sum(axis=0)
        grad_pooled = grad_logits @ fc_w  # (N, F)

        # max pooling gradients
        grad_conv_out = np.zeros_like(conv_out)
        for i in range(N):
            for f in range(F):
                p = max_pos[i, f]
                grad_conv_out[i, p, f] = grad_pooled[i, f]

        # ReLU gradient
        grad_conv_out[conv_out <= 0] = 0.0

        # Convolution gradients
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = np.zeros_like(conv_b)
        grad_emb = np.zeros_like(emb)

        for f in range(F):
            for p in range(L):
                window = emb[:, p:p+K, :]  # (N, K, E)
                g = grad_conv_out[:, p, f][:, None, None]  # (N, 1, 1)
                grad_conv_w[f] += np.sum(g * window, axis=0)
                grad_conv_b[f] += np.sum(grad_conv_out[:, p, f])
                grad_emb[:, p:p+K, :] += g * conv_w[f]

        # Embedding gradients (accumulate over positions)
        grad_embedding = np.zeros_like(embedding)
        np.add.at(grad_embedding, X_batch.ravel(), grad_emb.ravel())
        grad_embedding += L2 * embedding  # L2 on embedding? Usually yes.

        return [grad_embedding, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

    # Training loop
    n_train = X_train.shape[0]
    steps_per_epoch = math.ceil(n_train / BATCH)
    max_steps = min(MAX_EPOCHS * steps_per_epoch, math.ceil(SAMPLES / BATCH))

    best_val_acc = -1.0
    best_params = None

    for step in range(max_steps):
        if step % steps_per_epoch == 0:
            order = rng.permutation(n_train)
        batch_idx = order[(step % steps_per_epoch) * BATCH : (step % steps_per_epoch + 1) * BATCH]
        X_batch = X_train[batch_idx]
        y_batch = y_train[batch_idx]

        logits, cache = forward(X_batch, store_max_pos=True)
        grad_logits = softmax_cross_entropy_grad(logits, y_batch)
        grads = backward(grad_logits, cache)

        t += 1
        for i, (p, gr) in enumerate(zip(params, grads)):
            m[i] = 0.9 * m[i] + 0.1 * gr
            v[i] = 0.999 * v[i] + 0.001 * gr * gr
            m_hat = m[i] / (1 - 0.9 ** t)
            v_hat = v[i] / (1 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Validation every epoch
        if (step + 1) % steps_per_epoch == 0:
            val_logits, _ = forward(X_val)
            val_pred = np.argmax(val_logits, axis=1)
            val_acc = (val_pred == y_val).mean()
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_params = [p.copy() for p in params]
            # print(f"Epoch {(step+1)//steps_per_epoch}: val_acc={val_acc:.4f}", file=sys.stderr)

    # Use best params for final training on all data? The contract says: choose settings on tuning split, then train on all of train.
    # We'll retrain on full data with the same hyperparameters but starting from best_params? Or just use best_params?
    # To be safe, we'll do a final training pass on all data starting from best_params for a few epochs.
    if best_params is not None:
        params = best_params
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0
        # Train on full data for a few epochs (e.g., 5)
        for epoch in range(5):
            order = rng.permutation(n)
            for s in range(0, n, BATCH):
                idx = order[s:s+BATCH]
                X_batch = X_bytes[idx]
                y_batch = y[idx]
                logits, cache = forward(X_batch, store_max_pos=True)
                grad_logits = softmax_cross_entropy_grad(logits, y_batch)
                grads = backward(grad_logits, cache)
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m[i] = 0.9 * m[i] + 0.1 * gr
                    v[i] = 0.999 * v[i] + 0.001 * gr * gr
                    m_hat = m[i] / (1 - 0.9 ** t)
                    v_hat = v[i] / (1 - 0.999 ** t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    embedding, conv_w, conv_b, fc_w, fc_b = params

    # Write weights
    magic = 0x434E4E31  # 'CNN1'
    # Calculate expected size
    expected_size = 4*5 + 4*(256*E + F*K*E + F + C*F + C)
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<5i", magic, d, E, K, F, C))
        f.write(embedding.astype("<f4").tobytes())
        f.write(conv_w.astype("<f4").tobytes())
        f.write(conv_b.astype("<f4").tobytes())
        f.write(fc_w.astype("<f4").tobytes())
        f.write(fc_b.astype("<f4").tobytes())
    # Verify size
    import os
    if os.path.getsize(sys.argv[4]) != expected_size:
        raise RuntimeError("Weight file size mismatch")

if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weight format: magic 0x434E4E31, d, E, K, F, C (all int32).
 * Followed by float32 arrays: embedding[256][E], conv_w[F][K][E], conv_b[F], fc_w[C][F], fc_b[C]. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], F = hd[4], C = hd[5];
    if (d != 16 || C != 65 || E <= 0 || K <= 0 || F <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }
    int L = d - K + 1;  // 12
    long expected = 20L + 4L * (256L*E + (long)F*K*E + F + (long)C*F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *embedding = (const float *)(hd + 5);
    const float *conv_w = embedding + 256L * E;
    const float *conv_b = conv_w + (long)F * K * E;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *emb_buf = (float *)malloc(d * E * sizeof(float));      // 16 * E
    float *conv_out = (float *)malloc(L * F * sizeof(float));     // L * F
    float *pooled = (float *)malloc(F * sizeof(float));           // F
    float *scores = (float *)malloc(C * sizeof(float));           // C
    int *max_pos = (int *)malloc(F * sizeof(int));                // F

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int p = 0; p < d; p++) {
            const float *src = embedding + (long)xi[p] * E;
            float *dst = emb_buf + p * E;
            memcpy(dst, src, E * sizeof(float));
        }

        // Convolution + ReLU + track max position
        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            int max_p = 0;
            for (int p = 0; p < L; p++) {
                float sum = conv_b[f];
                const float *w = conv_w + ((long)f * K + 0) * E;
                for (int kk = 0; kk < K; kk++) {
                    const float *emb = emb_buf + (p + kk) * E;
                    for (int e = 0; e < E; e++) {
                        sum += emb[e] * w[kk * E + e];
                    }
                }
                // ReLU
                if (sum < 0) sum = 0;
                conv_out[p * F + f] = sum;
                if (sum > max_val) { max_val = sum; max_p = p; }
            }
            pooled[f] = max_val;
            max_pos[f] = max_p;
        }

        // Fully connected
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            const float *w = fc_w + (long)c * F;
            for (int f = 0; f < F; f++) sum += pooled[f] * w[f];
            scores[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb_buf); free(conv_out); free(pooled); free(scores); free(max_pos);
    return 0;
}
```