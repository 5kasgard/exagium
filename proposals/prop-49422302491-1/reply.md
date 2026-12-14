```hypothesis
A simple recurrent neural network (RNN) with learned byte embeddings should capture sequential dependencies in the 16‑byte context better than feedforward models and generalize better than an n‑gram on this small dataset. The RNN processes the context step by step, sharing parameters across positions, which is a natural fit for character‑level language modeling. If dev accuracy does not exceed label‑kn’s 0.5157 or inference cost per item is significantly higher than the n‑gram baseline, the hypothesis fails.
```

```python
"""RNN family for next‑character prediction: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: byte embeddings (256 × E) → vanilla RNN (tanh, hidden size H) → linear (H → 65).
Training: Adam lr=3e-3, L2=1e-4, minibatch 64, epochs=20 (full train after validation).
Hyperparameters (E, H) chosen on last 20% of train.in (file order), then retrained on all train.
Weights format: int32 magic 0x524E4E01, d, V, E, H, C; float32 emb[V][E], Wxh[E][H], Whh[H][H], bh[H], Why[H][C], by[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS_FULL = 20
EPOCHS_VAL = 5
VAL_FRAC = 0.2

# Hyperparameter grid (small for speed)
GRID = [
    {"embed_dim": 16, "hidden_size": 32},
    {"embed_dim": 16, "hidden_size": 64},
    {"embed_dim": 32, "hidden_size": 32},
    {"embed_dim": 32, "hidden_size": 64},
]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, targets):
    """logits: (B, C), targets: (B,) int64. Returns (B, C) gradient of loss w.r.t logits."""
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits, dtype=np.float32)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(B), targets] -= 1.0
    return probs / B

class RNN:
    def __init__(self, vocab_size, embed_dim, hidden_size, num_classes, rng):
        self.V, self.E, self.H, self.C = vocab_size, embed_dim, hidden_size, num_classes
        # Xavier initialization
        self.emb = (rng.uniform(-1, 1, (vocab_size, embed_dim)) * math.sqrt(6.0 / (vocab_size + embed_dim))).astype(np.float32)
        self.Wxh = (rng.uniform(-1, 1, (embed_dim, hidden_size)) * math.sqrt(6.0 / (embed_dim + hidden_size))).astype(np.float32)
        self.Whh = (rng.uniform(-1, 1, (hidden_size, hidden_size)) * math.sqrt(6.0 / (2 * hidden_size))).astype(np.float32)
        self.bh = np.zeros(hidden_size, np.float32)
        self.Why = (rng.uniform(-1, 1, (hidden_size, num_classes)) * math.sqrt(6.0 / (hidden_size + num_classes))).astype(np.float32)
        self.by = np.zeros(num_classes, np.float32)
        # Adam state
        self.params = [self.emb, self.Wxh, self.Whh, self.bh, self.Why, self.by]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, X):
        """X: (B, T) uint8. Returns logits (B, C) and cache for backward."""
        B, T = X.shape
        h = np.zeros((B, self.H), np.float32)
        hs = np.zeros((T, B, self.H), np.float32)
        xs = np.zeros((T, B, self.E), np.float32)
        for t in range(T):
            x_t = self.emb[X[:, t]]          # (B, E)
            xs[t] = x_t
            h = np.tanh(x_t @ self.Wxh + h @ self.Whh + self.bh)
            hs[t] = h
        logits = h @ self.Why + self.by
        return logits, (hs, xs)

    def backward(self, X, targets, cache, grad_logits):
        """Accumulates gradients into self.grads (list matching self.params)."""
        B, T = X.shape
        hs, xs = cache
        # Initialize grads
        grads = [np.zeros_like(p) for p in self.params]
        # Output layer
        h_last = hs[-1]
        grads[4] += h_last.T @ grad_logits          # Why
        grads[5] += grad_logits.sum(axis=0)         # by
        dh_next = grad_logits @ self.Why.T          # (B, H)
        # Backprop through time
        for t in reversed(range(T)):
            h_t = hs[t]
            x_t = xs[t]
            dtanh = (1 - h_t * h_t) * dh_next       # (B, H)
            # Wxh, bh
            grads[1] += x_t.T @ dtanh               # Wxh
            grads[3] += dtanh.sum(axis=0)           # bh
            # Whh
            if t > 0:
                h_prev = hs[t-1]
                grads[2] += h_prev.T @ dtanh        # Whh
            # Propagate to previous hidden state
            dh_next = dtanh @ self.Whh.T
            # Embedding gradients
            dxt = dtanh @ self.Wxh.T                # (B, E)
            # Scatter-add into embedding gradient
            idx = X[:, t]
            np.add.at(grads[0], idx, dxt)
        # L2 regularization
        for i, p in enumerate(self.params):
            grads[i] += L2 * p
        return grads

    def adam_step(self, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(self.params, grads)):
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            m_hat = self.m[i] / (1 - 0.9 ** self.t)
            v_hat = self.v[i] / (1 - 0.999 ** self.t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    def predict(self, X):
        logits, _ = self.forward(X)
        return logits.argmax(axis=1)

    def save(self, path):
        magic = 0x524E4E01
        d = 16  # fixed by task
        header = struct.pack("<6i", magic, d, self.V, self.E, self.H, self.C)
        data = b""
        for p in self.params:
            data += p.astype("<f4").tobytes()
        with open(path, "wb") as f:
            f.write(header + data)

def evaluate(model, X, y):
    preds = model.predict(X)
    return (preds == y).mean()

def train_split(model, X_train, y_train, X_val, y_val, epochs):
    n = X_train.shape[0]
    rng = np.random.default_rng(SEED)
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_train[idx], y_train[idx]
            logits, cache = model.forward(xb)
            g_logits = softmax_cross_entropy_grad(logits, yb)
            grads = model.backward(xb, yb, cache, g_logits)
            model.adam_step(grads)
    return evaluate(model, X_val, y_val)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X.shape[0]
    # Validation split (last 20% in file order)
    val_start = int(N * (1 - VAL_FRAC))
    X_train_full, y_train_full = X[:val_start], y[:val_start]
    X_val, y_val = X[val_start:], y[val_start:]

    best_acc = -1.0
    best_cfg = None
    best_params = None

    for cfg in GRID:
        rng = np.random.default_rng(SEED)
        model = RNN(256, cfg["embed_dim"], cfg["hidden_size"], C, rng)
        acc = train_split(model, X_train_full, y_train_full, X_val, y_val, EPOCHS_VAL)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            # Save parameters (deep copy)
            best_params = [p.copy() for p in model.params]

    # Retrain on full data with best config
    rng = np.random.default_rng(SEED)
    final_model = RNN(256, best_cfg["embed_dim"], best_cfg["hidden_size"], C, rng)
    # Restore best params as initialization
    for i, p in enumerate(best_params):
        final_model.params[i][:] = p
    # Train on full dataset
    train_split(final_model, X, y, X_val, y_val, EPOCHS_FULL)  # val not used, just for interface
    final_model.save(sys.argv[4])

if __name__ == "__main__":
    main()
```

```c
/* RNN inference: ./infer weights.bin in.rec N
 * Each input record is 16 bytes; output is one byte (class index 0..64).
 * Weights format: int32 magic 0x524E4E01, d, V, E, H, C;
 * float32 emb[V][E], Wxh[E][H], Whh[H][H], bh[H], Why[H][C], by[C]. */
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
    if (nw < 24 || hd[0] != 0x524E4E01) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], V = hd[2], E = hd[3], H = hd[4], C = hd[5];
    if (d != 16 || V != 256 || C != 65 || H <= 0 || E <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 24 + 4L * ((long)V * E + (long)E * H + (long)H * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *Wxh = emb + (long)V * E;
    const float *Whh = Wxh + (long)E * H;
    const float *bh  = Whh + (long)H * H;
    const float *Why = bh  + H;
    const float *by  = Why + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < d; t++) {
            const float *e = emb + (long)xi[t] * E;
            // h_new = tanh(e @ Wxh + h @ Whh + bh)
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k2 = 0; k2 < E; k2++) sum += e[k2] * Wxh[(long)k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * Whh[(long)k2 * H + j];
                h_new[j] = tanhf(sum);
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        // logits = h @ Why + by
        for (int c = 0; c < C; c++) {
            float sum = by[c];
            for (int j = 0; j < H; j++) sum += h[j] * Why[(long)j * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(h); free(h_new); free(logits);
    return 0;
}
```