```hypothesis
Family: label-embmlp (shared character embeddings + 1-hidden-layer MLP).
Why: Character-level language modeling benefits from distributed representations that capture similarity between characters (e.g., vowels, consonants). A shared embedding across the 16 context positions reduces parameters vs. one-hot and allows generalization. A single ReLU layer adds non-linearity to model interactions. This architecture is a classic neural probabilistic language model (Bengio et al. 2003) adapted to bytes. It should beat Kneser-Ney (0.5157) by learning richer patterns while remaining fast at inference (only matrix-vector products).
Failure signal: If dev accuracy ≤ 0.5157 or inference cost exceeds label-kn by >2×, the family does not improve on the baseline.
```

```python
"""label-embmlp: shared embeddings + 1-hidden-layer MLP for next-byte prediction.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format: magic(0x454D424C), d, C, E, H, mapping[256], emb[C*E], W1[d*E*H], b1[H], W2[H*C], b2[C] (all float32 little-endian)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
SEED = 1
EMB_DIM = 32
HIDDEN_DIM = 128
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
MAGIC = 0x454D424C  # "EMBL"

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
    class_chars = card["class_chars"]   # list of 65 single-character strings

    # Build byte->class_index mapping (0..64)
    byte_to_idx = np.zeros(256, dtype=np.uint8)
    for idx, ch in enumerate(class_chars):
        byte_to_idx[ord(ch)] = idx

    # Load training data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # already 0..64
    n = X_bytes.shape[0]

    # Map input bytes to class indices
    X = byte_to_idx[X_bytes]  # shape (n, d), values 0..64

    # Split for validation (last 20% in file order)
    split = int(0.8 * n)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]
    n_train = X_train.shape[0]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    E = EMB_DIM
    H = HIDDEN_DIM
    emb = (rng.uniform(-1, 1, (C, E)) * math.sqrt(6.0 / C)).astype(np.float32)
    W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X_idx):
        # X_idx: (batch, d) int64
        # Embedding lookup
        x_emb = emb[X_idx]                 # (batch, d, E)
        x_flat = x_emb.reshape(-1, d * E)  # (batch, d*E)
        # Hidden layer
        h = x_flat @ W1 + b1
        h = np.maximum(h, 0)               # ReLU
        # Output logits
        logits = h @ W2 + b2
        return logits, h, x_flat

    def loss_and_grad(X_idx, y_idx):
        batch = X_idx.shape[0]
        logits, h, x_flat = forward(X_idx)
        # Softmax cross-entropy
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        # Gradient on logits
        dlogits = probs.copy()
        dlogits[np.arange(batch), y_idx] -= 1.0
        dlogits /= batch
        # Backprop
        dW2 = h.T @ dlogits + L2 * W2
        db2 = dlogits.sum(axis=0)
        dh = dlogits @ W2.T
        dh[h == 0] = 0.0  # ReLU gradient
        dW1 = x_flat.T @ dh + L2 * W1
        db1 = dh.sum(axis=0)
        dx_flat = dh @ W1.T
        # Embedding gradients
        demb = np.zeros_like(emb)
        dx_emb = dx_flat.reshape(batch, d, E)
        np.add.at(demb, X_idx, dx_emb)
        return demb, dW1, db1, dW2, db2

    # Training loop
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_train))
    for _ in range(epochs):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s + BATCH]
            X_batch = X_train[idx]
            y_batch = y_train[idx]
            grads = loss_and_grad(X_batch, y_batch)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    with open(sys.argv[4], "wb") as f:
        # Header
        f.write(struct.pack("<5I", MAGIC, d, C, E, H))
        # Mapping table (256 bytes)
        f.write(byte_to_idx.tobytes())
        # Parameters
        for p in params:
            f.write(p.astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```

```c
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte class index (0..64).
 * Weights format: see train.py. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }

    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x454D424C) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], E = hd[3], H = hd[4];
    if (d != 16 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    // Mapping table (256 bytes) starts after 5 uint32 = 20 bytes
    const unsigned char *mapping = wb + 20;
    // Parameters follow
    const float *emb = (const float *)(mapping + 256);
    const float *W1 = emb + (long)C * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    // Validate total size
    long expected = 20 + 256
        + (long)C * E * 4
        + (long)d * E * H * 4
        + (long)H * 4
        + (long)H * C * 4
        + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_flat = malloc(sizeof(float) * d * E);
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup: concatenate embeddings for each of the 16 bytes
        for (int j = 0; j < d; j++) {
            int idx = mapping[xi[j]];  // 0..64
            const float *e = emb + (long)idx * E;
            memcpy(x_flat + j * E, e, E * sizeof(float));
        }

        // Hidden layer: h = ReLU(x_flat @ W1 + b1)
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) sum += x_flat[v] * W1[(long)v * H + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }

        // Output logits: logits = h @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(long)u * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```