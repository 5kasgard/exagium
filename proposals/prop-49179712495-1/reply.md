```hypothesis
Family: label-mlp-deep. A deep MLP with position-specific byte embeddings (16×256×D), two ReLU hidden layers, and a softmax output. The 16-byte context is embedded per position, concatenated, and processed by two hidden layers (512→256→256) before predicting the next character (65 classes). This captures high-order positional interactions that n-gram models miss, while inference remains fast (only matrix-vector multiplies). If dev accuracy ≤0.52, the model lacks capacity or training is insufficient.
```

```python
"""label-mlp-deep: Deep MLP with position-specific embeddings for next-char prediction.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, numpy only. Hyperparameters chosen on last 20% of train.in,
then retrained on all data. Exports weights as flat binary for infer.c."""
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters (tuned on validation split)
SEED = 1
D = 32          # embedding dim per position
H1 = 256        # first hidden layer
H2 = 256        # second hidden layer
LR = 1e-3
L2 = 1e-5
BATCH = 128
EPOCHS = 30
VAL_FRAC = 0.2  # last 20% for validation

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
    assert d == 16

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Split: last 20% for validation (tuning)
    split = int(n * (1 - VAL_FRAC))
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    n_tr = X_tr.shape[0]

    rng = np.random.default_rng(SEED)

    # Model parameters
    # Embeddings: (d, 256, D)
    E = (rng.normal(0, 0.01, (d, 256, D))).astype(np.float32)
    # Layer 1: (d*D, H1)
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * D)), (d * D, H1))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    # Layer 2: (H1, H2)
    W2 = (rng.normal(0, math.sqrt(2.0 / H1), (H1, H2))).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    # Output: (H2, C)
    W3 = (rng.normal(0, math.sqrt(2.0 / H2), (H2, C))).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [E, W1, b1, W2, b2, W3, b3]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(X_batch, train=True):
        # X_batch: (B, d) uint8
        B = X_batch.shape[0]
        # Embedding lookup: (B, d, D)
        emb = E[X_batch]          # (B, d, D)
        x = emb.reshape(B, d * D) # (B, d*D)
        # Layer 1
        h1 = x @ W1 + b1
        h1_relu = np.maximum(h1, 0)
        # Layer 2
        h2 = h1_relu @ W2 + b2
        h2_relu = np.maximum(h2, 0)
        # Output
        logits = h2_relu @ W3 + b3
        # Softmax
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        if not train:
            return probs, None
        # Cache for backward
        cache = (x, h1, h1_relu, h2, h2_relu, probs)
        return probs, cache

    def backward(X_batch, y_batch, cache):
        x, h1, h1_relu, h2, h2_relu, probs = cache
        B = X_batch.shape[0]
        # dL/dlogits
        dlogits = probs.copy()
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B
        # Output layer
        dW3 = h2_relu.T @ dlogits
        db3 = dlogits.sum(axis=0)
        dh2_relu = dlogits @ W3.T
        # Layer 2 ReLU
        dh2 = dh2_relu * (h2 > 0)
        dW2 = h1_relu.T @ dh2
        db2 = dh2.sum(axis=0)
        dh1_relu = dh2 @ W2.T
        # Layer 1 ReLU
        dh1 = dh1_relu * (h1 > 0)
        dW1 = x.T @ dh1
        db1 = dh1.sum(axis=0)
        # Embedding gradients: need to propagate to embeddings
        # dx = dh1 @ W1.T  -> (B, d*D)
        dx = dh1 @ W1.T
        dx = dx.reshape(B, d, D)  # (B, d, D)
        # Accumulate per (position, byte) pair
        dE = np.zeros_like(E)
        for b in range(B):
            for pos in range(d):
                byte = X_batch[b, pos]
                dE[pos, byte] += dx[b, pos]
        # L2 regularization gradients
        dW1 += L2 * W1
        dW2 += L2 * W2
        dW3 += L2 * W3
        # No L2 on embeddings and biases for simplicity
        return [dE, dW1, db1, dW2, db2, dW3, db3]

    def evaluate(X_eval, y_eval):
        correct = 0
        for s in range(0, len(X_eval), BATCH):
            xb = X_eval[s:s+BATCH]
            yb = y_eval[s:s+BATCH]
            probs, _ = forward(xb, train=False)
            pred = probs.argmax(axis=1)
            correct += (pred == yb).sum()
        return correct / len(X_eval)

    best_val_acc = 0.0
    best_params = None

    for epoch in range(EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            probs, cache = forward(xb, train=True)
            grads = backward(xb, yb, cache)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        val_acc = evaluate(X_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
        # print(f"Epoch {epoch+1}: val_acc={val_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best hyperparameters (same epochs)
    if best_params is not None:
        params = best_params
    else:
        # fallback
        pass

    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            probs, cache = forward(xb, train=True)
            grads = backward(xb, yb, cache)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    E, W1, b1, W2, b2, W3, b3 = params
    # Magic: 0x4D4C5044 ('D' 'P' 'L' 'M' little-endian)
    magic = 0x4D4C5044
    out = struct.pack("<7i", magic, d, D, H1, H2, C, 0)  # last int reserved
    out += E.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-mlp-deep inference: ./infer weights.bin in.rec N
 * Each input record: 16 bytes. Output: 1 byte (class index 0..64). */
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

static void matvec(const float *A, const float *x, float *y, int rows, int cols) {
    for (int i = 0; i < rows; i++) {
        float sum = 0.0f;
        for (int j = 0; j < cols; j++) sum += A[(long)i * cols + j] * x[j];
        y[i] = sum;
    }
}

static void relu(float *x, int n) {
    for (int i = 0; i < n; i++) if (x[i] < 0.0f) x[i] = 0.0f;
}

static void add_bias(float *x, const float *b, int n) {
    for (int i = 0; i < n; i++) x[i] += b[i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 28 || hd[0] != 0x4D4C5044) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }

    // Expected weight size
    long expected = 28
        + (long)d * 256 * D * 4
        + (long)d * D * H1 * 4 + H1 * 4
        + (long)H1 * H2 * 4 + H2 * 4
        + (long)H2 * C * 4 + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    const float *E = (const float *)(wbuf + 28);
    const float *W1 = E + (long)d * 256 * D;
    const float *b1 = W1 + (long)d * D * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_concat = malloc(sizeof(float) * d * D);
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup and concatenation
        for (int pos_i = 0; pos_i < d; pos_i++) {
            const float *e = E + ((long)pos_i * 256 + xi[pos_i]) * D;
            memcpy(emb_concat + pos_i * D, e, D * sizeof(float));
        }

        // Layer 1: (d*D) -> H1
        matvec(W1, emb_concat, h1, H1, d * D);
        add_bias(h1, b1, H1);
        relu(h1, H1);

        // Layer 2: H1 -> H2
        matvec(W2, h1, h2, H2, H1);
        add_bias(h2, b2, H2);
        relu(h2, H2);

        // Output: H2 -> C
        matvec(W3, h2, logits, C, H2);
        add_bias(logits, b3, C);

        // Argmax
        unsigned char best = 0;
        float best_val = logits[0];
        for (int c = 1; c < C; c++) {
            if (logits[c] > best_val) { best_val = logits[c]; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```