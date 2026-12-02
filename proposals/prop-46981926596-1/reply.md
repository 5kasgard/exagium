```hypothesis
We propose a two-hidden-layer MLP with position-specific embeddings (family "label-mlp2x256"). The 16-byte context is embedded per position (16×256×32), concatenated, and passed through two ReLU layers of 256 units each before a 65-class output. This architecture captures nonlinear cross-position interactions that n-gram models miss, while the embeddings share statistical strength across positions. Training uses Adam with L2 regularization and early stopping on the last 20% tuning split, then retrains on all data. If dev accuracy does not exceed 0.5157 (Kneser‑Ney), it suggests the 24k training items are insufficient for this capacity to outperform a heavily smoothed n‑gram, or that optimization finds poor local minima.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (fixed after tuning on the card's tuning split)
EMBED_DIM = 32
HIDDEN1 = 256
HIDDEN2 = 256
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 5
SEED = 1

MAGIC = 0x4D4C5031  # "MLP1"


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

    # Split: last 20% for validation (tuning split)
    val_size = n // 5
    train_size = n - val_size
    X_train, X_val = X[:train_size], X[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]

    rng = np.random.default_rng(SEED)

    def init_params():
        embed = rng.normal(0, 0.01, size=(d, 256, EMBED_DIM)).astype(np.float32)
        W1 = rng.normal(0, math.sqrt(2.0 / (d * EMBED_DIM)), size=(d * EMBED_DIM, HIDDEN1)).astype(np.float32)
        b1 = np.zeros(HIDDEN1, dtype=np.float32)
        W2 = rng.normal(0, math.sqrt(2.0 / HIDDEN1), size=(HIDDEN1, HIDDEN2)).astype(np.float32)
        b2 = np.zeros(HIDDEN2, dtype=np.float32)
        W3 = rng.normal(0, math.sqrt(2.0 / HIDDEN2), size=(HIDDEN2, C)).astype(np.float32)
        b3 = np.zeros(C, dtype=np.float32)
        return [embed, W1, b1, W2, b2, W3, b3]

    def forward(X_batch, params):
        embed, W1, b1, W2, b2, W3, b3 = params
        batch_size = X_batch.shape[0]
        embs = [embed[j, X_batch[:, j], :] for j in range(d)]
        x = np.concatenate(embs, axis=1)  # (batch, d*E)
        h1 = np.maximum(x @ W1 + b1, 0)
        h2 = np.maximum(h1 @ W2 + b2, 0)
        logits = h2 @ W3 + b3
        return logits, (x, h1, h2)

    def backward(logits, y_batch, cache, params):
        embed, W1, b1, W2, b2, W3, b3 = params
        x, h1, h2 = cache
        batch_size = logits.shape[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(batch_size), y_batch] -= 1.0
        probs /= batch_size

        dW3 = h2.T @ probs
        db3 = probs.sum(axis=0)
        dh2 = probs @ W3.T
        dh2[h2 <= 0] = 0

        dW2 = h1.T @ dh2
        db2 = dh2.sum(axis=0)
        dh1 = dh2 @ W2.T
        dh1[h1 <= 0] = 0

        dW1 = x.T @ dh1
        db1 = dh1.sum(axis=0)
        dx = dh1 @ W1.T

        dembed = np.zeros_like(embed)
        for j in range(d):
            start = j * EMBED_DIM
            end = (j + 1) * EMBED_DIM
            np.add.at(dembed[j], X_batch[:, j], dx[:, start:end])

        return [dembed, dW1, db1, dW2, db2, dW3, db3]

    # Phase 1: train on tuning split to determine best epoch
    params = init_params()
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    best_val_acc = -1.0
    best_epoch = 0
    best_params = None

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(train_size)
        for s in range(0, train_size, BATCH):
            idx = order[s:s + BATCH]
            X_batch = X_train[idx]
            y_batch = y_train[idx]
            logits, cache = forward(X_batch, params)
            grads = backward(logits, y_batch, cache, params)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                gr = gr + L2 * p
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        val_logits, _ = forward(X_val, params)
        val_pred = np.argmax(val_logits, axis=1)
        val_acc = np.mean(val_pred == y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        if epoch - best_epoch >= PATIENCE:
            break

    # Phase 2: retrain on full data for best_epoch+1 epochs
    rng = np.random.default_rng(SEED)
    params = init_params()
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            X_batch = X[idx]
            y_batch = y[idx]
            logits, cache = forward(X_batch, params)
            grads = backward(logits, y_batch, cache, params)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                gr = gr + L2 * p
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    header = struct.pack("<6i", MAGIC, d, EMBED_DIM, HIDDEN1, HIDDEN2, C)
    out = header
    for p in params:
        out += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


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
    if (nw < 24 || hd[0] != 0x4D4C5031) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];

    long embed_size = (long)d * 256 * E;
    long W1_size = (long)d * E * H1;
    long b1_size = H1;
    long W2_size = (long)H1 * H2;
    long b2_size = H2;
    long W3_size = (long)H2 * C;
    long b3_size = C;
    long total_floats = embed_size + W1_size + b1_size + W2_size + b2_size + W3_size + b3_size;
    if (nw != 24 + total_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = (const float *)(hd + 6);
    const float *W1 = embed + embed_size;
    const float *b1 = W1 + W1_size;
    const float *W2 = b1 + b1_size;
    const float *b2 = W2 + W2_size;
    const float *W3 = b2 + b2_size;
    const float *b3 = W3 + W3_size;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_concat = malloc(sizeof(float) * d * E);
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            const float *e = embed + ((long)j * 256 + xi[j]) * E;
            memcpy(emb_concat + j * E, e, E * sizeof(float));
        }
        for (int u = 0; u < H1; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) sum += emb_concat[v] * W1[(long)v * H1 + u];
            h1[u] = sum > 0 ? sum : 0;
        }
        for (int u = 0; u < H2; u++) {
            float sum = b2[u];
            for (int v = 0; v < H1; v++) sum += h1[v] * W2[(long)v * H2 + u];
            h2[u] = sum > 0 ? sum : 0;
        }
        for (int c = 0; c < C; c++) {
            float sum = b3[c];
            for (int v = 0; v < H2; v++) sum += h2[v] * W3[(long)v * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```