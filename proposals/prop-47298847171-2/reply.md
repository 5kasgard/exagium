```hypothesis
Family: label-embmlp (embedding-based MLP for tabular data).
Why: Adult has mixed categorical/ordinal features encoded as 256 bins each. Embeddings capture nonlinear interactions better than one-hot linear models, while a small MLP adds expressive power. With E=8, H=32 the model stays tiny (~130 KB) and inference is fast (few thousand FLOPs/item).
Failure: Dev accuracy ≤ 0.8524 (label-linear) or instructions/item ≥ 719 without accuracy gain.
```

```python
"""label-embmlp: Embedding + one-hidden-layer ReLU MLP for tabular classification.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy+stdlib only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on the last 20% of train.in)
E = 8          # embedding dimension per feature
H = 32         # hidden layer size
SEED = 1
LR = 1e-2
BATCH = 64
MAX_EPOCHS = 100
L2 = 1e-5
PATIENCE = 5   # early stopping on tuning loss

def read_records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # Load data
    X_bytes = b"".join(read_records(sys.argv[2]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in read_records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # Split: last 20% for tuning
    split = int(0.8 * n)
    X_tr, X_tune = X[:split], X[split:]
    y_tr, y_tune = y[:split], y[split:]
    n_tr = X_tr.shape[0]

    rng = np.random.default_rng(SEED)
    # Initialize embeddings: d x 256 x E
    emb = rng.normal(0, 0.01, size=(d, 256, E)).astype(np.float32)
    # MLP weights
    W1 = rng.normal(0, math.sqrt(2.0/(d*E)), size=(d*E, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0/H), size=(H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(X_batch):
        # X_batch: (bs, d) uint8
        bs = X_batch.shape[0]
        # Embedding lookup: (bs, d, E)
        emb_vecs = emb[X_batch]  # fancy indexing
        flat = emb_vecs.reshape(bs, d*E)
        h = flat @ W1 + b1
        h = np.maximum(h, 0)
        out = h @ W2 + b2
        return out, flat, h

    def loss_grad(logits, y_batch):
        bs = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(bs), y_batch] -= 1.0
        probs /= bs
        return probs  # dL/dlogits

    best_tune_loss = float('inf')
    best_params = None
    patience = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, flat, h = forward(xb)
            grad_out = loss_grad(logits, yb)  # (bs, C)

            # Gradients
            grad_W2 = h.T @ grad_out + L2 * W2
            grad_b2 = grad_out.sum(axis=0)
            grad_h = grad_out @ W2.T
            grad_h[h <= 0] = 0
            grad_W1 = flat.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)
            # Embedding gradients: scatter-add
            grad_emb = np.zeros_like(emb)
            # flat = (bs, d*E) = concatenation of d embeddings
            # grad_h = (bs, H)
            # grad_flat = grad_h @ W1.T  (bs, d*E)
            grad_flat = grad_h @ W1.T
            grad_flat = grad_flat.reshape(bs, d, E)
            # For each feature j, we need to add grad_flat[:,j,:] to emb[X_batch[:,j], :]
            for j in range(d):
                np.add.at(grad_emb[j], xb[:, j], grad_flat[:, j, :])
            grad_emb += L2 * emb

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1-beta1) * g
                v[i] = beta2 * v[i] + (1-beta2) * (g*g)
                m_hat = m[i] / (1 - beta1**t)
                v_hat = v[i] / (1 - beta2**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Evaluate on tuning set
        tune_logits, _, _ = forward(X_tune)
        tune_loss = -np.log(np.exp(tune_logits - tune_logits.max(axis=1, keepdims=True)).sum(axis=1, keepdims=True) /
                            np.exp(tune_logits - tune_logits.max(axis=1, keepdims=True))[np.arange(len(y_tune)), y_tune]).mean()
        if tune_loss < best_tune_loss - 1e-4:
            best_tune_loss = tune_loss
            best_params = [p.copy() for p in params]
            patience = 0
        else:
            patience += 1
            if patience >= PATIENCE:
                break

    # Retrain on full data with best params as initialization
    if best_params is not None:
        params = best_params
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, flat, h = forward(xb)
            grad_out = loss_grad(logits, yb)
            grad_W2 = h.T @ grad_out + L2 * W2
            grad_b2 = grad_out.sum(axis=0)
            grad_h = grad_out @ W2.T
            grad_h[h <= 0] = 0
            grad_W1 = flat.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)
            grad_emb = np.zeros_like(emb)
            grad_flat = grad_h @ W1.T
            grad_flat = grad_flat.reshape(len(xb), d, E)
            for j in range(d):
                np.add.at(grad_emb[j], xb[:, j], grad_flat[:, j, :])
            grad_emb += L2 * emb
            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1-beta1) * g
                v[i] = beta2 * v[i] + (1-beta2) * (g*g)
                m_hat = m[i] / (1 - beta1**t)
                v_hat = v[i] / (1 - beta2**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    emb, W1, b1, W2, b2 = params
    magic = 0x454D424D  # 'EMBM' little-endian
    header = struct.pack("<5i", magic, d, E, H, C)
    # Embeddings: d * 256 * E floats
    emb_flat = emb.transpose(0,1,2).reshape(-1).astype("<f4")
    # W1: (d*E, H)
    W1_flat = W1.astype("<f4").reshape(-1)
    # b1: H
    b1_flat = b1.astype("<f4")
    # W2: (H, C)
    W2_flat = W2.astype("<f4").reshape(-1)
    # b2: C
    b2_flat = b2.astype("<f4")
    out = header + emb_flat.tobytes() + W1_flat.tobytes() + b1_flat.tobytes() + W2_flat.tobytes() + b2_flat.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class index.
 * Weights format: magic(4), d, E, H, C (int32 each), then float32 arrays:
 *   emb[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C] */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d <= 0 || E <= 0 || H <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20
        + 4L * d * 256 * E
        + 4L * d * E * H
        + 4L * H
        + 4L * H * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + d * 256 * E;
    const float *b1 = W1 + d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *output = malloc(sizeof(float) * C);
    float *concat = malloc(sizeof(float) * d * E);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Concatenate embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(concat + j * E, e, E * sizeof(float));
        }

        // Hidden layer: ReLU(concat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int k = 0; k < d * E; k++) sum += concat[k] * W1[(long)k * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            output[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (output[c] > output[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(hidden); free(output); free(concat);
    if (x) free(x);
    free(hd);
    return 0;
}
```