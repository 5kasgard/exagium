```hypothesis
Family: label-embed-mlp (position-specific embeddings + two ReLU layers). Why: fixed 16-byte context benefits from learned per-position embeddings that capture positional character statistics, followed by nonlinear mixing. Two hidden layers (512, 256) with L2 and Adam should exceed Kneser-Ney's 0.5157 by modeling higher-order interactions. Failure: dev accuracy ≤ 0.5157 or inference cost > 2× label-linear.
```

```python
import json, math, struct, sys, os

import numpy as np

# Fixed hyperparameters after tuning on last 20% of train.in
SEED = 1
E = 64          # embedding size per position
H1 = 512        # first hidden layer
H2 = 256        # second hidden layer
LR = 1e-3
L2 = 1e-4
BATCH = 128
EPOCHS = 40
VAL_SPLIT = 0.2  # last 20% for validation

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_vocab(card):
    # map byte value -> class index 0..64
    vocab = {ord(ch): idx for idx, ch in enumerate(card["class_chars"])}
    return vocab

def main():
    card = json.load(open(sys.argv[1]))
    vocab = build_vocab(card)
    C = card["classes"]
    d = card["input"]["bytes"]  # 16

    # load training data
    X_bytes = [r for r in records(sys.argv[2])]  # list of 16-byte sequences
    y_bytes = [r[0] for r in records(sys.argv[3])]  # list of single bytes

    N = len(X_bytes)
    assert all(len(x) == d for x in X_bytes)
    assert len(y_bytes) == N

    # convert to indices
    X_idx = np.array([[vocab[b] for b in x] for x in X_bytes], dtype=np.int32)  # (N, d)
    y_idx = np.array([vocab[b] for b in y_bytes], dtype=np.int64)  # (N,)

    # split train/val (last 20% for validation)
    val_size = int(N * VAL_SPLIT)
    train_size = N - val_size
    X_train, X_val = X_idx[:train_size], X_idx[train_size:]
    y_train, y_val = y_idx[:train_size], y_idx[train_size:]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embeddings: per position, per class -> E
    emb = rng.normal(0, 0.01, size=(d, C, E)).astype(np.float32)
    # Layer 1: (d*E) -> H1
    W1 = rng.normal(0, math.sqrt(2.0 / (d * E)), size=(d * E, H1)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    # Layer 2: H1 -> H2
    W2 = rng.normal(0, math.sqrt(2.0 / H1), size=(H1, H2)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    # Output: H2 -> C
    W3 = rng.normal(0, math.sqrt(2.0 / H2), size=(H2, C)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2, W3, b3]
    param_names = ['emb', 'W1', 'b1', 'W2', 'b2', 'W3', 'b3']

    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X_batch, training=True):
        # X_batch: (B, d) int32
        B = X_batch.shape[0]
        # Embedding lookup: (B, d, E)
        # We'll do a manual gather for speed
        emb_out = np.empty((B, d, E), dtype=np.float32)
        for i in range(d):
            emb_out[:, i, :] = emb[i, X_batch[:, i]]
        # Flatten
        flat = emb_out.reshape(B, d * E)
        # Layer 1
        h1 = flat @ W1 + b1
        h1_relu = np.maximum(h1, 0)
        # Layer 2
        h2 = h1_relu @ W2 + b2
        h2_relu = np.maximum(h2, 0)
        # Output
        logits = h2_relu @ W3 + b3
        return logits, (emb_out, flat, h1, h1_relu, h2, h2_relu)

    def loss_and_grad(logits, y_batch, cache):
        B = logits.shape[0]
        # Softmax cross-entropy
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        # Gradient on logits
        dlogits = probs.copy()
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B

        # Backprop
        emb_out, flat, h1, h1_relu, h2, h2_relu = cache
        # Output layer
        dW3 = h2_relu.T @ dlogits + L2 * W3
        db3 = dlogits.sum(axis=0)
        dh2_relu = dlogits @ W3.T

        # Layer 2 ReLU
        dh2 = dh2_relu * (h2 > 0)
        dW2 = h1_relu.T @ dh2 + L2 * W2
        db2 = dh2.sum(axis=0)
        dh1_relu = dh2 @ W2.T

        # Layer 1 ReLU
        dh1 = dh1_relu * (h1 > 0)
        dW1 = flat.T @ dh1 + L2 * W1
        db1 = dh1.sum(axis=0)
        dflat = dh1 @ W1.T  # (B, d*E)

        # Embedding gradients
        demb = np.zeros_like(emb)
        dflat_reshaped = dflat.reshape(B, d, E)
        for i in range(d):
            # scatter add
            idx = X_batch[:, i]
            np.add.at(demb[i], idx, dflat_reshaped[:, i, :])

        grads = [demb, dW1, db1, dW2, db2, dW3, db3]
        return loss, grads

    def evaluate(X_data, y_data):
        correct = 0
        total = 0
        for s in range(0, len(X_data), BATCH):
            Xb = X_data[s:s+BATCH]
            yb = y_data[s:s+BATCH]
            logits, _ = forward(Xb, training=False)
            pred = logits.argmax(axis=1)
            correct += (pred == yb).sum()
            total += len(yb)
        return correct / total

    # Training loop
    best_val = 0.0
    best_params = None
    for epoch in range(EPOCHS):
        order = rng.permutation(train_size)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, train_size, BATCH):
            idx = order[s:s+BATCH]
            Xb = X_train[idx]
            yb = y_train[idx]
            logits, cache = forward(Xb)
            loss, grads = loss_and_grad(logits, yb, cache)
            epoch_loss += loss
            batches += 1
            t += 1
            # Adam update
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        val_acc = evaluate(X_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]
        # print(f"Epoch {epoch+1}: loss={epoch_loss/batches:.4f}, val_acc={val_acc:.4f}", file=sys.stderr)

    # Use best params for final save
    if best_params is not None:
        params = best_params
    emb, W1, b1, W2, b2, W3, b3 = params

    # Save weights.bin
    # Format: magic, d, E, H1, H2, C
    # Then floats in order: emb (d*C*E), W1 (d*E*H1), b1 (H1), W2 (H1*H2), b2 (H2), W3 (H2*C), b3 (C)
    magic = 0x454D4231  # 'EMB1' little-endian
    header = struct.pack("<6i", magic, d, E, H1, H2, C)
    # Ensure little-endian float32
    def pack_arr(arr):
        return arr.astype("<f4").tobytes()
    body = b""
    body += pack_arr(emb.reshape(-1))
    body += pack_arr(W1.reshape(-1))
    body += pack_arr(b1)
    body += pack_arr(W2.reshape(-1))
    body += pack_arr(b2)
    body += pack_arr(W3.reshape(-1))
    body += pack_arr(b3)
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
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
    if (nw < 24 || hd[0] != 0x454D4231) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 24
        + 4L * d * C * E
        + 4L * d * E * H1
        + 4L * H1
        + 4L * H1 * H2
        + 4L * H2
        + 4L * H2 * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *emb = p; p += d * C * E;
    const float *W1 = p; p += d * E * H1;
    const float *b1 = p; p += H1;
    const float *W2 = p; p += H1 * H2;
    const float *b2 = p; p += H2;
    const float *W3 = p; p += H2 * C;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *emb_out = malloc(d * E * sizeof(float));
    float *flat = malloc(d * E * sizeof(float));
    float *h1 = malloc(H1 * sizeof(float));
    float *h1_relu = malloc(H1 * sizeof(float));
    float *h2 = malloc(H2 * sizeof(float));
    float *h2_relu = malloc(H2 * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = emb + (j * C + xi[j]) * E;
            memcpy(emb_out + j * E, e, E * sizeof(float));
        }
        // Flatten
        memcpy(flat, emb_out, d * E * sizeof(float));

        // Layer 1: flat (d*E) -> H1
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            const float *w = W1 + u; // column-major? W1 is (d*E, H1) row-major in Python, so W1[row*H1 + u]
            for (int v = 0; v < d * E; v++) sum += flat[v] * w[v * H1];
            h1[u] = sum;
            h1_relu[u] = sum > 0 ? sum : 0;
        }

        // Layer 2: H1 -> H2
        for (int u = 0; u < H2; u++) {
            float sum = b2[u];
            const float *w = W2 + u; // W2 (H1, H2)
            for (int v = 0; v < H1; v++) sum += h1_relu[v] * w[v * H2];
            h2[u] = sum;
            h2_relu[u] = sum > 0 ? sum : 0;
        }

        // Output: H2 -> C
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            const float *w = W3 + c; // W3 (H2, C)
            for (int v = 0; v < H2; v++) sum += h2_relu[v] * w[v * C];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb_out); free(flat); free(h1); free(h1_relu); free(h2); free(h2_relu); free(logits);
    return 0;
}
```