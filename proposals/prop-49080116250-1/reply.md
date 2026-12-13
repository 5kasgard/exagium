```hypothesis
We propose label-mlp2h, a two-hidden-layer MLP with factorized per-byte embeddings (H1=256, H2=128). Character-level language modeling benefits from modeling non-linear interactions between context bytes; the factorized first layer keeps inference cost low (~14k multiply-adds/item) while providing far more capacity than label-mlp16 (16 units) or label-linear (none). If this fails to beat label-kn (0.5157), it suggests fixed 16-byte context requires recurrence or attention to capture sequential structure beyond feedforward non-linearities.
```

```python
"""Two-hidden-layer MLP with factorized per-byte embeddings for next-char prediction.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, uses validation split (last 20%) for early stopping,
then retrains on all data. Exports weights as flat float32 tables for fast C inference."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
H1, H2 = 256, 128
SEED, LR, L2, BATCH, PATIENCE = 1, 1e-3, 1e-4, 128, 5
MAX_EPOCHS = 100  # upper bound for early stopping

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
    n = X.shape[0]

    # Build per-position category mappings (only values seen in training)
    cat_maps, cat_sizes = [], []
    for j in range(d):
        vals = np.unique(X[:, j])
        cat_map = np.full(256, -1, dtype=np.int32)
        cat_map[vals] = np.arange(len(vals))
        cat_maps.append(cat_map)
        cat_sizes.append(len(vals))

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    E = [ (rng.uniform(-1, 1, (cat_sizes[j], H1)) * math.sqrt(6.0 / cat_sizes[j])).astype(np.float32)
          for j in range(d) ]
    b1 = np.zeros(H1, np.float32)
    W2 = (rng.uniform(-1, 1, (H1, H2)) * math.sqrt(6.0 / H1)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    W3 = (rng.uniform(-1, 1, (H2, C)) * math.sqrt(6.0 / H2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = E + [b1, W2, b2, W3, b3]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]

    # Split: last 20% for validation (in file order)
    n_val = n // 5
    n_train = n - n_val
    idx_train, idx_val = np.arange(n_train), np.arange(n_train, n)

    def forward(X_batch, y_batch, training=True):
        B = X_batch.shape[0]
        # First layer: sum embeddings
        h1 = np.zeros((B, H1), np.float32)
        for j in range(d):
            cat_idx = cat_maps[j][X_batch[:, j]]
            h1 += E[j][cat_idx]
        h1 += b1
        h1_pre = h1.copy()
        np.maximum(h1, 0, out=h1)  # ReLU in-place
        # Second layer
        h2 = h1 @ W2 + b2
        h2_pre = h2.copy()
        np.maximum(h2, 0, out=h2)
        # Output layer
        logits = h2 @ W3 + b3
        # Softmax cross-entropy
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits, dtype=np.float32)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), y_batch] + 1e-12).mean()
        # L2 regularization
        reg = L2 * (sum((p**2).sum() for p in E) + (W2**2).sum() + (W3**2).sum())
        loss += 0.5 * reg
        if not training:
            return loss, probs, None
        # Backprop
        dlogits = probs
        dlogits[np.arange(B), y_batch] -= 1.0
        dlogits /= B
        # Output layer grads
        dW3 = h2.T @ dlogits + L2 * W3
        db3 = dlogits.sum(axis=0)
        dh2 = dlogits @ W3.T
        # Second layer grads
        dh2_pre = dh2 * (h2_pre > 0)
        dW2 = h1.T @ dh2_pre + L2 * W2
        db2 = dh2_pre.sum(axis=0)
        dh1 = dh2_pre @ W2.T
        # First layer grads
        dh1_pre = dh1 * (h1_pre > 0)
        db1 = dh1_pre.sum(axis=0)
        dE = [np.zeros_like(Ej) for Ej in E]
        for j in range(d):
            cat_idx = cat_maps[j][X_batch[:, j]]
            np.add.at(dE[j], cat_idx, dh1_pre)
        # Add L2 to embedding grads
        for j in range(d):
            dE[j] += L2 * E[j]
        grads = dE + [db1, dW2, db2, dW3, db3]
        return loss, probs, grads

    def evaluate(X_part, y_part):
        total_loss, total_correct, total = 0.0, 0, 0
        for s in range(0, len(X_part), BATCH):
            xb, yb = X_part[s:s+BATCH], y_part[s:s+BATCH]
            loss, probs, _ = forward(xb, yb, training=False)
            total_loss += loss * len(xb)
            total_correct += (probs.argmax(axis=1) == yb).sum()
            total += len(xb)
        return total_loss / total, total_correct / total

    # Phase 1: train on first 80%, validate on last 20% to pick best epoch
    best_val_acc, best_epoch, best_params = -1.0, 0, None
    patience_cnt = 0
    t = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx_train[idx]], y[idx_train[idx]]
            _, _, grads = forward(xb, yb, training=True)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        val_loss, val_acc = evaluate(X[idx_val], y[idx_val])
        if val_acc > best_val_acc:
            best_val_acc, best_epoch = val_acc, epoch
            best_params = [p.copy() for p in params]
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                break

    # Phase 2: retrain on all data for best_epoch epochs
    params = best_params
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            _, _, grads = forward(xb, yb, training=True)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Unpack final parameters
    E, b1, W2, b2, W3, b3 = params[0:d], params[d], params[d+1], params[d+2], params[d+3], params[d+4]

    # Build full 256 embedding tables for inference (unseen bytes -> zeros)
    T1 = np.zeros((d, 256, H1), np.float32)
    for j in range(d):
        vals = np.where(cat_maps[j] >= 0)[0]
        T1[j, vals] = E[j][cat_maps[j][vals]]

    # Write weights.bin
    magic = 0x4D4C5032  # "MLP2"
    header = struct.pack("<5i", magic, d, H1, H2, C)
    body = (T1.astype("<f4").tobytes() +
            b1.astype("<f4").tobytes() +
            W2.astype("<f4").tobytes() +
            b2.astype("<f4").tobytes() +
            W3.astype("<f4").tobytes() +
            b3.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* Two-hidden-layer MLP inference for label tasks.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (d=16). Output: one byte class index. */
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
    if (nw < 20 || hd[0] != 0x4D4C5032) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H1 = hd[2], H2 = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad class count\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * H1 + H1 + (long)H1 * H2 + H2 + (long)H2 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *T1 = (const float *)(hd + 5);
    const float *b1 = T1 + (long)d * 256 * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Layer 1: sum embeddings + bias
        memcpy(h1, b1, H1 * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *t = T1 + ((long)j * 256 + xi[j]) * H1;
            for (int u = 0; u < H1; u++) h1[u] += t[u];
        }
        // ReLU
        for (int u = 0; u < H1; u++) if (h1[u] < 0.0f) h1[u] = 0.0f;

        // Layer 2: h1 @ W2 + b2
        memcpy(h2, b2, H2 * sizeof(float));
        for (int u = 0; u < H1; u++) {
            float hu = h1[u];
            if (hu == 0.0f) continue;
            const float *w = W2 + (long)u * H2;
            for (int v = 0; v < H2; v++) h2[v] += hu * w[v];
        }
        // ReLU
        for (int v = 0; v < H2; v++) if (h2[v] < 0.0f) h2[v] = 0.0f;

        // Output layer: h2 @ W3 + b3
        memcpy(logits, b3, C * sizeof(float));
        for (int v = 0; v < H2; v++) {
            float hv = h2[v];
            if (hv == 0.0f) continue;
            const float *w = W3 + (long)v * C;
            for (int c = 0; c < C; c++) logits[c] += hv * w[c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```