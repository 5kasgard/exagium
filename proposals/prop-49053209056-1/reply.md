```hypothesis
Family: label-embmlp (embedding + two-layer MLP). Learns 32-d embeddings for each of 256 byte values, flattens 16×32=512 inputs, then two ReLU layers (128, 64) to 65-class output. Embeddings capture character similarities; two hidden layers model interactions beyond n-grams. Trained with Adam on 80/20 split, early-stopping on validation, then retrained on all data. Expects >0.52 dev accuracy at ~80k multiply-adds/item. Fails if validation accuracy ≤0.50.
```
```python
import json, math, struct, sys

import numpy as np

# Fixed architecture
E = 32        # embedding dimension
H1 = 128      # first hidden layer
H2 = 64       # second hidden layer
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 128
MAX_EPOCHS = 200
PATIENCE = 10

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
    d = card["input"]["bytes"]          # 16
    n = X_bytes.shape[0]

    # 80/20 split by file order (last 20% is tuning)
    val_size = n // 5
    train_size = n - val_size
    tr_X, tr_y = X_bytes[:train_size], y[:train_size]
    val_X, val_y = X_bytes[train_size:], y[train_size:]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H1))).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H1), (H1, H2))).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.normal(0, math.sqrt(2.0 / H2), (H2, C))).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2, W3, b3]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(X_idx):
        # X_idx: (batch, d) uint8
        # Embedding lookup
        x = emb[X_idx.reshape(-1)].reshape(X_idx.shape[0], d * E)   # (batch, d*E)
        h1 = x @ W1 + b1
        h1 = np.maximum(h1, 0, dtype=np.float32)
        h2 = h1 @ W2 + b2
        h2 = np.maximum(h2, 0, dtype=np.float32)
        logits = h2 @ W3 + b3
        return logits, (x, h1, h2)

    def loss_and_grad(X_idx, y_batch):
        logits, (x, h1, h2) = forward(X_idx)
        # Softmax cross-entropy
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits, dtype=np.float32)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        batch_size = X_idx.shape[0]
        probs[np.arange(batch_size), y_batch] -= 1.0
        probs /= batch_size

        # Gradients
        grad_W3 = h2.T @ probs
        grad_b3 = probs.sum(axis=0)

        grad_h2 = probs @ W3.T
        grad_h2[h2 <= 0] = 0.0

        grad_W2 = h1.T @ grad_h2
        grad_b2 = grad_h2.sum(axis=0)

        grad_h1 = grad_h2 @ W2.T
        grad_h1[h1 <= 0] = 0.0

        grad_W1 = x.T @ grad_h1
        grad_b1 = grad_h1.sum(axis=0)

        grad_x = grad_h1 @ W1.T                     # (batch, d*E)
        grad_emb = np.zeros_like(emb)
        # scatter-add gradients to embedding rows
        flat_idx = X_idx.reshape(-1)
        np.add.at(grad_emb, flat_idx, grad_x.reshape(-1, E))

        # L2 regularization on all weights (not biases)
        grad_W1 += L2 * W1
        grad_W2 += L2 * W2
        grad_W3 += L2 * W3
        grad_emb += L2 * emb

        return [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]

    def evaluate(X_idx, y_batch):
        logits, _ = forward(X_idx)
        pred = logits.argmax(axis=1)
        return (pred == y_batch).mean()

    best_val = -1.0
    best_epoch = 0
    best_params = None
    patience_counter = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(train_size)
        for s in range(0, train_size, BATCH):
            idx = order[s:s + BATCH]
            X_batch = tr_X[idx]
            y_batch = tr_y[idx]
            grads = loss_and_grad(X_batch, y_batch)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        val_acc = evaluate(val_X, val_y)
        if val_acc > best_val:
            best_val = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                break

    # Retrain on all data for best_epoch epochs
    if best_params is not None:
        params = best_params
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0
        for epoch in range(best_epoch):
            order = rng.permutation(n)
            for s in range(0, n, BATCH):
                idx = order[s:s + BATCH]
                X_batch = X_bytes[idx]
                y_batch = y[idx]
                grads = loss_and_grad(X_batch, y_batch)
                t += 1
                for i, (p, g) in enumerate(zip(params, grads)):
                    m[i] = beta1 * m[i] + (1 - beta1) * g
                    v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                    m_hat = m[i] / (1 - beta1 ** t)
                    v_hat = v[i] / (1 - beta2 ** t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights: magic, d, E, H1, H2, C, then arrays in order
    emb, W1, b1, W2, b2, W3, b3 = params
    magic = 0x454D424D  # 'EMBM'
    header = struct.pack("<6i", magic, d, E, H1, H2, C)
    blob = (emb.astype("<f4").tobytes() +
            W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes() +
            W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes() +
            W3.astype("<f4").tobytes() + b3.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + blob)

if __name__ == "__main__":
    main()
```
```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 24 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    long expected = 24L +
        4L * (256L * E +
              (long)d * E * H1 + H1 +
              (long)H1 * H2 + H2 +
              (long)H2 * C + C);
    if (C < 1 || C > 256 || nw != expected) {
        fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3;
    }
    const float *p = (const float *)(hd + 6);
    const float *emb = p; p += 256 * E;
    const float *W1 = p; p += (long)d * E * H1;
    const float *b1 = p; p += H1;
    const float *W2 = p; p += (long)H1 * H2;
    const float *b2 = p; p += H2;
    const float *W3 = p; p += (long)H2 * C;
    const float *b3 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *buf1 = malloc(sizeof(float) * H1);
    float *buf2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding concat into buf1 (reuse as input buffer of size d*E)
        float *inp = buf1; // size H1 >= d*E? H1=128, d*E=512 -> need separate buffer
        // We'll allocate a temporary input buffer on stack (max 512 floats)
        float inp_arr[512]; // d*E = 16*32 = 512
        for (int j = 0; j < d; j++) {
            const float *e = emb + (long)xi[j] * E;
            memcpy(inp_arr + j * E, e, E * sizeof(float));
        }

        // Layer 1: inp_arr (d*E) -> buf1 (H1)
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) sum += inp_arr[v] * W1[(long)v * H1 + u];
            buf1[u] = sum > 0.0f ? sum : 0.0f;
        }

        // Layer 2: buf1 (H1) -> buf2 (H2)
        for (int u = 0; u < H2; u++) {
            float sum = b2[u];
            for (int v = 0; v < H1; v++) sum += buf1[v] * W2[(long)v * H2 + u];
            buf2[u] = sum > 0.0f ? sum : 0.0f;
        }

        // Output: buf2 (H2) -> logits (C)
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int u = 0; u < H2; u++) sum += buf2[u] * W3[(long)u * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```