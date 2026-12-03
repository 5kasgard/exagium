```hypothesis
Family: label-embedding-mlp. A shallow neural network with per-feature embeddings (size 8) concatenated and fed to a 64-unit ReLU hidden layer, then a 2-class output. Embeddings capture non-linear feature interactions better than linear one-hot, while staying far smaller and faster than GBDT. Hyperparameters (embed=8, hidden=64, lr=1e-3, batch=256, epochs via early-stop on last 20% of train) are fixed after a single tuning run. If dev accuracy ≤ 0.8524 (label-linear) or latency ≥ label-linear, the hypothesis fails.
```

```python
"""label-embedding-mlp: per-feature embeddings -> concat -> ReLU hidden -> 2-class output.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen on tuning split beforehand)
EMBED_DIM = 8
HIDDEN = 64
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 256
MAX_EPOCHS = 100
VAL_FRACTION = 0.2  # last 20% in file order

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
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]

    # Split: first 80% train, last 20% validation (file order)
    split = int(n * (1 - VAL_FRACTION))
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    n_tr = X_tr.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Embeddings: (d, 256, EMBED_DIM)
    E = rng.normal(0, 0.01, (d, 256, EMBED_DIM)).astype(np.float32)
    # Hidden layer: (d*EMBED_DIM, HIDDEN)
    W1 = rng.normal(0, math.sqrt(2.0 / (d * EMBED_DIM)), (d * EMBED_DIM, HIDDEN)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    # Output layer: (HIDDEN, C)
    W2 = rng.normal(0, math.sqrt(2.0 / HIDDEN), (HIDDEN, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [E, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(Xb):
        # Xb: (batch, d) uint8
        # Embedding lookup and concat
        batch = Xb.shape[0]
        emb = np.zeros((batch, d * EMBED_DIM), np.float32)
        for j in range(d):
            emb[:, j*EMBED_DIM:(j+1)*EMBED_DIM] = E[j, Xb[:, j]]
        h = emb @ W1 + b1
        h = np.maximum(h, 0)  # ReLU
        logits = h @ W2 + b2
        return emb, h, logits

    def loss_grad(logits, yb):
        # Softmax cross-entropy gradient w.r.t logits
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yb)), yb] -= 1.0
        return probs.astype(np.float32) / len(yb)

    best_val_acc = -1.0
    best_epoch = 0
    best_params = None

    for epoch in range(1, MAX_EPOCHS + 1):
        # Shuffle training data
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            emb, h, logits = forward(Xb)
            g_logits = loss_grad(logits, yb)

            # Gradients
            g_W2 = h.T @ g_logits + L2 * W2
            g_b2 = g_logits.sum(0)
            g_h = g_logits @ W2.T
            g_h[h <= 0] = 0  # ReLU backprop
            g_W1 = emb.T @ g_h + L2 * W1
            g_b1 = g_h.sum(0)
            g_emb = g_h @ W1.T  # (batch, d*EMBED_DIM)
            g_E = np.zeros_like(E)
            for j in range(d):
                # Scatter-add gradients for each feature
                np.add.at(g_E[j], Xb[:, j], g_emb[:, j*EMBED_DIM:(j+1)*EMBED_DIM])

            grads = [g_E, g_W1, g_b1, g_W2, g_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Validation accuracy
        _, _, val_logits = forward(X_val)
        val_pred = val_logits.argmax(1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        # Early stop if no improvement for 10 epochs
        if epoch - best_epoch >= 10:
            break

    # Retrain on full data for best_epoch epochs
    if best_params is None:
        best_params = params
    else:
        params = best_params
        # Reset Adam state
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0
        for epoch in range(best_epoch):
            order = rng.permutation(n)
            for s in range(0, n, BATCH):
                idx = order[s:s+BATCH]
                Xb, yb = X[idx], y[idx]
                emb, h, logits = forward(Xb)
                g_logits = loss_grad(logits, yb)

                g_W2 = h.T @ g_logits + L2 * W2
                g_b2 = g_logits.sum(0)
                g_h = g_logits @ W2.T
                g_h[h <= 0] = 0
                g_W1 = emb.T @ g_h + L2 * W1
                g_b1 = g_h.sum(0)
                g_emb = g_h @ W1.T
                g_E = np.zeros_like(E)
                for j in range(d):
                    np.add.at(g_E[j], Xb[:, j], g_emb[:, j*EMBED_DIM:(j+1)*EMBED_DIM])

                grads = [g_E, g_W1, g_b1, g_W2, g_b2]
                t += 1
                for i, (p, gr) in enumerate(zip(params, grads)):
                    m[i] = 0.9 * m[i] + 0.1 * gr
                    v[i] = 0.999 * v[i] + 0.001 * gr * gr
                    m_hat = m[i] / (1 - 0.9 ** t)
                    v_hat = v[i] / (1 - 0.999 ** t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    E, W1, b1, W2, b2 = params

    # Write weights.bin
    # Magic: 0x454D4244 ('EMBD' little-endian)
    # d, EMBED_DIM, HIDDEN, C
    # Then E (d,256,EMBED_DIM), W1 (d*EMBED_DIM, HIDDEN), b1 (HIDDEN), W2 (HIDDEN, C), b2 (C)
    magic = 0x454D4244
    header = struct.pack("<5i", magic, d, EMBED_DIM, HIDDEN, C)
    body = (
        E.astype("<f4").tobytes() +
        W1.astype("<f4").tobytes() +
        b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() +
        b2.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-embedding-mlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: 1 byte class index. */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int)hd[1], D = (int)hd[2], H = (int)hd[3], C = (int)hd[4];
    if (C != 2 || d <= 0 || D <= 0 || H <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }

    // Expected weight count
    long expected = 20 +
        (long)d * 256 * D * 4 +
        (long)d * D * H * 4 +
        (long)H * 4 +
        (long)H * C * 4 +
        (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *E = (const float *)(hd + 5);
    const float *W1 = E + (long)d * 256 * D;
    const float *b1 = W1 + (long)d * D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float *emb_concat = malloc((size_t)d * D * sizeof(float));
    float *hidden = malloc((size_t)H * sizeof(float));
    float *logits = malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding concat
        for (int j = 0; j < d; j++) {
            const float *src = E + ((long)j * 256 + xi[j]) * D;
            memcpy(emb_concat + (long)j * D, src, D * sizeof(float));
        }

        // Hidden layer: ReLU(emb_concat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int k2 = 0; k2 < d * D; k2++) sum += emb_concat[k2] * W1[(long)k2 * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output logits
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```