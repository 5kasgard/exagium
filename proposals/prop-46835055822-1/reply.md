```hypothesis
Family: label-embmlp. Learned per-position byte embeddings (E=8) concatenated into a 128-d vector, one ReLU hidden layer (H=64), then linear to 65 classes. Embeddings capture local character statistics better than one-hot; the small MLP models non-linear interactions. Trained with Adam on 80%/20% train/tune split for early stopping, then retrained on all data. Expected to exceed label-linear's 0.3375 dev accuracy with comparable or lower inference cost (≈12k FLOPs/item). Fails if dev accuracy ≤0.3375 or inference ns/item > label-linear.
```

```python
"""label-embmlp: per-position byte embeddings + 1-hidden-layer MLP.
train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters
E = 8          # embedding dimension per position
H = 64         # hidden layer size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 128
MAX_EPOCHS = 50
PATIENCE = 5   # early stopping on tune split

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
    d = X_bytes.shape[1]          # 16
    N = X_bytes.shape[0]

    # Split: first 80% train, last 20% tune (file order)
    split = int(0.8 * N)
    X_tr, X_te = X_bytes[:split], X_bytes[split:]
    y_tr, y_te = y[:split], y[split:]

    rng = np.random.default_rng(SEED)

    # Initialize embeddings: (d, 256, E)
    emb = (rng.normal(0, 0.01, (d, 256, E))).astype(np.float32)
    # Hidden layer: (d*E, H)
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * E)), (d * E, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # Output layer: (H, C)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(X_idx):
        # X_idx: (batch, d) uint8
        # Embedding lookup
        batch = X_idx.shape[0]
        x = np.empty((batch, d * E), np.float32)
        for j in range(d):
            x[:, j*E:(j+1)*E] = emb[j, X_idx[:, j]]
        h = x @ W1 + b1
        h = np.maximum(h, 0)  # ReLU
        logits = h @ W2 + b2
        return logits, h, x

    def loss_and_grad(X_idx, y_batch):
        logits, h, x = forward(X_idx)
        # Softmax cross-entropy
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        batch_size = len(y_batch)
        probs[np.arange(batch_size), y_batch] -= 1.0
        probs /= batch_size  # dL/dlogits
        # Gradients
        grad_W2 = h.T @ probs + L2 * W2
        grad_b2 = probs.sum(axis=0)
        grad_h = probs @ W2.T
        grad_h[h <= 0] = 0.0  # ReLU backprop
        grad_W1 = x.T @ grad_h + L2 * W1
        grad_b1 = grad_h.sum(axis=0)
        # Embedding gradients
        grad_emb = np.zeros_like(emb)
        for j in range(d):
            idx = X_idx[:, j]
            grad_x_j = grad_h[:, j*E:(j+1)*E]
            np.add.at(grad_emb[j], idx, grad_x_j)
        grad_emb += L2 * emb
        loss = -np.log(probs[np.arange(batch_size), y_batch] + 1e-12).mean()
        return loss, [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]

    def evaluate(X_idx, y_idx):
        logits, _, _ = forward(X_idx)
        preds = logits.argmax(axis=1)
        return (preds == y_idx).mean()

    best_acc = -1.0
    best_params = None
    wait = 0

    n_tr = len(y_tr)
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            X_batch = X_tr[idx]
            y_batch = y_tr[idx]
            _, grads = loss_and_grad(X_batch, y_batch)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Evaluate on tune split
        acc = evaluate(X_te, y_te)
        if acc > best_acc:
            best_acc = acc
            best_params = [p.copy() for p in params]
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    # Retrain on all data for the same number of epochs as best (or just use best_params)
    # Simpler: use best_params directly (they are from early stopping on tune).
    # But to follow "train on all of train", we do a few more epochs on full data starting from best_params.
    params = best_params
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n_all = N
    order = rng.permutation(n_all)
    for epoch in range(3):  # few epochs on full data
        for s in range(0, n_all, BATCH):
            idx = order[s:s+BATCH]
            X_batch = X_bytes[idx]
            y_batch = y[idx]
            _, grads = loss_and_grad(X_batch, y_batch)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    emb, W1, b1, W2, b2 = params

    # Save weights
    # Magic: 0x454D424C ('L','B','M','E' little-endian)
    magic = 0x454D424C
    header = struct.pack("<5i", magic, d, E, H, C)
    # Flatten embeddings: (d, 256, E) -> (d*256*E)
    emb_flat = emb.astype("<f4").tobytes()
    W1_flat = W1.astype("<f4").tobytes()
    b1_flat = b1.astype("<f4").tobytes()
    W2_flat = W2.astype("<f4").tobytes()
    b2_flat = b2.astype("<f4").tobytes()
    out = header + emb_flat + W1_flat + b1_flat + W2_flat + b2_flat
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    if (nw < 20 || hd[0] != 0x454D424C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || E != 8 || H != 64 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup and concatenate
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            for (int u = 0; u < E; u++) {
                // We'll accumulate directly into hidden after W1 multiply
                // But we need the concatenated vector first. Let's do a small buffer.
            }
        }
        // Better: compute hidden = concat(emb) @ W1 + b1
        // We'll use a temporary array for concatenated embeddings.
        float concat[16 * 8]; // d*E = 128
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(concat + j * E, e, E * sizeof(float));
        }
        // hidden = concat @ W1 + b1
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) {
                sum += concat[v] * W1[(long)v * H + u];
            }
            hidden[u] = sum > 0.0f ? sum : 0.0f; // ReLU
        }
        // scores = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) {
                sum += hidden[u] * W2[(long)u * C + c];
            }
            scores[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(hidden);
    free(scores);
    return 0;
}
```