```hypothesis
Family: label-emb-mlp (embedding + one ReLU hidden layer).  
Why: The 16-byte context benefits from learned embeddings per position and nonlinear interactions via a hidden layer, which a linear model cannot capture. With proper regularization, this should improve accuracy over label-linear (33.75%) while keeping inference fast (few hundred microseconds per item).  
Failure: If dev accuracy ≤ 0.3375 or inference cost > 2× label-linear, the model does not meet the goal.
```

```python
"""label-emb-mlp: Embedding + one ReLU hidden layer for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Tunes embedding dim D and hidden size H on last 20% of train.in, then trains on all data.
Exports weights: magic 0x4C424D45, int32 d, D, H, C; float32 embeddings[d][256][D], W1[d*D][H], b1[H], W2[H][C], b2[C]."""
import json, math, os, struct, sys

import numpy as np

# Force single-threaded BLAS
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000
TUNE_EPOCHS = 10

# Hyperparameter grid for tuning
D_GRID = [8, 16, 32]
H_GRID = [32, 64, 128]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    """Return gradient of cross-entropy w.r.t. logits (already averaged over batch)."""
    probs = logits - logits.max(axis=1, keepdims=True)
    np.exp(probs, out=probs)
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    probs /= len(y)
    return probs.astype(np.float32)

def forward(embeddings, W1, b1, W2, b2, X_idx, D, H, C):
    """X_idx: (n, d) uint8. Returns logits (n, C)."""
    n, d = X_idx.shape
    # Flatten embeddings: (n, d*D)
    flat = np.empty((n, d * D), dtype=np.float32)
    for j in range(d):
        flat[:, j*D:(j+1)*D] = embeddings[j, X_idx[:, j]]
    # Hidden layer
    hidden = flat @ W1 + b1
    np.maximum(hidden, 0, out=hidden)  # ReLU
    # Output
    logits = hidden @ W2 + b2
    return logits, flat, hidden

def train_model(X_idx, y, d, C, D, H, epochs, rng, verbose=False):
    """Train and return (embeddings, W1, b1, W2, b2)."""
    n = X_idx.shape[0]
    # Initialize parameters
    embeddings = (rng.normal(0, 0.01, (d, 256, D))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0 / (d * D)), (d * D, H))).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    params = [embeddings, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xi, yi = X_idx[idx], y[idx]
            # Forward
            logits, flat, hidden = forward(embeddings, W1, b1, W2, b2, xi, D, H, C)
            # Loss gradient
            g_logits = softmax_cross_entropy_grad(logits, yi)
            # Backprop
            g_W2 = hidden.T @ g_logits
            g_b2 = g_logits.sum(axis=0)
            g_hidden = g_logits @ W2.T
            g_hidden[hidden == 0] = 0  # ReLU gradient
            g_W1 = flat.T @ g_hidden
            g_b1 = g_hidden.sum(axis=0)
            # Gradient w.r.t. flat embeddings
            g_flat = g_hidden @ W1.T
            # Scatter back to embeddings
            g_embeddings = np.zeros_like(embeddings)
            for j in range(d):
                # g_flat[:, j*D:(j+1)*D] accumulates into g_embeddings[j, xi[:, j]]
                np.add.at(g_embeddings[j], xi[:, j], g_flat[:, j*D:(j+1)*D])

            grads = [g_embeddings, g_W1, g_b1, g_W2, g_b2]
            # L2 regularization
            for p, gr in zip(params, grads):
                gr += L2 * p

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] *= 0.9; m[i] += 0.1 * gr
                v[i] *= 0.999; v[i] += 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        if verbose:
            logits, _, _ = forward(embeddings, W1, b1, W2, b2, X_idx, D, H, C)
            acc = (logits.argmax(axis=1) == y).mean()
            print(f"  epoch {epoch+1}: train acc {acc:.4f}")

    return embeddings, W1, b1, W2, b2

def evaluate(embeddings, W1, b1, W2, b2, X_idx, y, D, H, C):
    logits, _, _ = forward(embeddings, W1, b1, W2, b2, X_idx, D, H, C)
    return (logits.argmax(axis=1) == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Split: last 20% for tuning
    split = int(0.8 * n)
    X_train, X_val = X_bytes[:split], X_bytes[split:]
    y_train, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)

    # Hyperparameter tuning
    best_acc = -1
    best_params = None
    best_weights = None
    for D in D_GRID:
        for H in H_GRID:
            if D * H > 2000:  # keep model small
                continue
            print(f"Tuning D={D}, H={H}...", file=sys.stderr)
            emb, W1, b1, W2, b2 = train_model(X_train, y_train, d, C, D, H, TUNE_EPOCHS, rng)
            acc = evaluate(emb, W1, b1, W2, b2, X_val, y_val, D, H, C)
            print(f"  val acc: {acc:.4f}", file=sys.stderr)
            if acc > best_acc:
                best_acc = acc
                best_params = (D, H)
                best_weights = (emb, W1, b1, W2, b2)

    D, H = best_params
    print(f"Best: D={D}, H={H}, val acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full data
    print("Retraining on full data...", file=sys.stderr)
    emb, W1, b1, W2, b2 = train_model(X_bytes, y, d, C, D, H, MAX_EPOCHS, rng)

    # Save weights
    magic = 0x4C424D45  # 'L','B','M','E' in little-endian
    header = struct.pack("<5i", magic, d, D, H, C)
    # Flatten embeddings: d * 256 * D floats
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
/* label-emb-mlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=16). Output record: 1 byte (class index).
 * Weights format: magic 0x4C424D45, int32 d, D, H, C;
 * float32 embeddings[d][256][D], W1[d*D][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x4C424D45) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H <= 0 || C <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }

    long expected = 20
        + 4L * d * 256 * D          // embeddings
        + 4L * d * D * H            // W1
        + 4L * H                    // b1
        + 4L * H * C                // W2
        + 4L * C;                   // b2
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + d * 256 * D;
    const float *b1 = W1 + d * D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = (float *)malloc(sizeof(float) * H);
    float *scores = (float *)malloc(sizeof(float) * C);
    if (!hidden || !scores) { fprintf(stderr, "malloc failed\n"); exit(3); }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // hidden = b1
        memcpy(hidden, b1, H * sizeof(float));
        // Add embeddings * W1
        for (int j = 0; j < d; j++) {
            const float *e = emb + (j * 256 + xi[j]) * D;
            for (int kk = 0; kk < D; kk++) {
                float ev = e[kk];
                if (ev == 0.0f) continue;
                const float *w1_col = W1 + (j * D + kk) * H;
                for (int h = 0; h < H; h++) hidden[h] += ev * w1_col[h];
            }
        }
        // ReLU
        for (int h = 0; h < H; h++) if (hidden[h] < 0.0f) hidden[h] = 0.0f;

        // scores = b2
        memcpy(scores, b2, C * sizeof(float));
        // hidden * W2
        for (int h = 0; h < H; h++) {
            float hv = hidden[h];
            if (hv == 0.0f) continue;
            const float *w2_row = W2 + h * C;
            for (int c = 0; c < C; c++) scores[c] += hv * w2_row[c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```