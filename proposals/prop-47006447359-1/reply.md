```hypothesis
A position-aware MLP with learned per-position byte embeddings (16×256×E) followed by one ReLU hidden layer (H) and a linear output layer can model nonlinear character interactions that n-grams miss. With E=32, H=128, Adam (lr=1e-3, L2=1e-5), and 50 epochs on the full 24k training set (tuning on the last 20% for early stopping), we expect dev accuracy > 0.52. If accuracy stays ≤ 0.5157, the added capacity does not help.
```

```python
"""Position-aware MLP for next-byte prediction: 16 context bytes -> 65 classes.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-threaded, stdlib+numpy only.
Architecture: per-position embedding (16 * 256 * E) -> concat -> ReLU(H) -> linear(65).
Exported weights: magic 0x4D4C5031, d, E, H, C; then float32 arrays in order:
  emb[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on last 20% of train.in)
E = 32          # embedding size per position
H = 128         # hidden layer size
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 64
EPOCHS = 50
VAL_FRAC = 0.2  # last 20% for validation (tuning split)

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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Split: first 80% train, last 20% validation (file order)
    split = int(n * (1 - VAL_FRAC))
    X_tr, X_val = X_bytes[:split], X_bytes[split:]
    y_tr, y_val = y[:split], y[split:]
    n_tr = X_tr.shape[0]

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
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_val_acc = -1.0
    best_params = None

    def forward(Xb):
        # Xb: (batch, d) uint8
        batch = Xb.shape[0]
        # Embedding lookup: (batch, d, E)
        e = emb[Xb, np.arange(256)[:, None]?]  # Can't vectorize easily with fancy indexing across d
        # Instead, loop over positions (d=16 small)
        e = np.empty((batch, d, E), dtype=np.float32)
        for j in range(d):
            e[:, j, :] = emb[j, Xb[:, j], :]
        x = e.reshape(batch, d * E)
        h = x @ W1 + b1
        h = np.maximum(h, 0)  # ReLU
        logits = h @ W2 + b2
        return logits, h, x

    def loss_and_grad(Xb, yb):
        batch = Xb.shape[0]
        logits, h, x = forward(Xb)
        # Softmax + cross-entropy
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(batch), yb] + 1e-12).mean()
        # Gradient on logits
        dlogits = probs.copy()
        dlogits[np.arange(batch), yb] -= 1.0
        dlogits /= batch
        # Output layer grads
        dW2 = h.T @ dlogits
        db2 = dlogits.sum(axis=0)
        # Hidden layer grads
        dh = dlogits @ W2.T
        dh[h <= 0] = 0  # ReLU grad
        dW1 = x.T @ dh
        db1 = dh.sum(axis=0)
        # Embedding grads
        demb = np.zeros_like(emb)
        dx = dh @ W1.T  # (batch, d*E)
        dx = dx.reshape(batch, d, E)
        for j in range(d):
            # accumulate gradients for each byte value
            np.add.at(demb[j], Xb[:, j], dx[:, j, :])
        # L2 regularization
        loss += 0.5 * L2 * (np.sum(emb*emb) + np.sum(W1*W1) + np.sum(W2*W2))
        demb += L2 * emb
        dW1 += L2 * W1
        dW2 += L2 * W2
        grads = [demb, dW1, db1, dW2, db2]
        return loss, grads

    def evaluate(Xv, yv):
        logits, _, _ = forward(Xv)
        preds = logits.argmax(axis=1)
        return (preds == yv).mean()

    # Training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            loss, grads = loss_and_grad(Xb, yb)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)
        # Validation
        val_acc = evaluate(X_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    # Use best params for final export (train on all data? The contract says: choose settings on tuning split, then train on all of train.)
    # We'll do one more pass on full training data starting from best_params (or just use best_params).
    # To be safe, we'll retrain on full data for a few epochs with best_params as initialization.
    if best_params is not None:
        params = best_params
        m = [np.zeros_like(p) for p in params]
        v = [np.zeros_like(p) for p in params]
        t = 0
        for epoch in range(5):  # few epochs on full data
            order = rng.permutation(n)
            for s in range(0, n, BATCH):
                idx = order[s:s+BATCH]
                Xb, yb = X_bytes[idx], y[idx]
                loss, grads = loss_and_grad(Xb, yb)
                t += 1
                for i, (p, g) in enumerate(zip(params, grads)):
                    m[i] = beta1 * m[i] + (1 - beta1) * g
                    v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                    m_hat = m[i] / (1 - beta1 ** t)
                    v_hat = v[i] / (1 - beta2 ** t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    emb, W1, b1, W2, b2 = params

    # Pack weights: magic, d, E, H, C (int32)
    header = struct.pack("<5i", 0x4D4C5031, d, E, H, C)
    # Flatten in order: emb (d,256,E), W1 (d*E,H), b1 (H), W2 (H,C), b2 (C)
    body = (emb.astype("<f4").tobytes() +
            W1.astype("<f4").tobytes() +
            b1.astype("<f4").tobytes() +
            W2.astype("<f4").tobytes() +
            b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* Position-aware MLP inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (d=16). Output record: 1 byte (class 0..64).
 * Weights format: magic 0x4D4C5031, d, E, H, C (int32), then float32 arrays:
 *   emb[d][256][E], W1[d*E][H], b1[H], W2[H][C], b2[C] (all row-major). */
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
    if (nw < 20 || hd[0] != 0x4D4C5031) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    float *concat = malloc(sizeof(float) * d * E);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup + concat
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(concat + j * E, e, E * sizeof(float));
        }

        // Hidden layer: ReLU(concat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int k = 0; k < d * E; k++) sum += concat[k] * W1[(long)k * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer: logits = hidden @ W2 + b2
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

    free(hidden); free(logits); free(concat);
    return 0;
}
```