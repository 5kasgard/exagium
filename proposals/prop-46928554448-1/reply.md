```hypothesis
Family: label-posmlp (Positional MLP). Uses position-specific byte embeddings concatenated into a 256-d vector (16 positions × 16-d embeddings), then one ReLU hidden layer (64 units) and a linear output to 65 classes. Unlike bag-of-words models (label-linear, label-mlp16), it preserves order information critical for character-level language modeling. Distributed embeddings and a hidden layer should generalize better than Kneser-Ney on the 24k training sequences. If dev accuracy ≤ 0.5157, the data is too small for neural nets to beat smoothed n-grams.
```

```python
"""label-posmlp: Positional MLP for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 12345), single thread, stdlib+numpy only.
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all data.
Weights format: magic 0x504F534D, d, E, H, C; float32 embeddings[d*256*E], W1[(d*E)*H], b1[H], W2[H*C], b2[C] (if H>0) else W1[(d*E)*C], b1[C]."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid for tuning split
GRID = [
    {"E": 8, "H": 0, "lr": 3e-3, "l2": 1e-4, "epochs": 30, "batch": 64},
    {"E": 8, "H": 32, "lr": 3e-3, "l2": 1e-4, "epochs": 30, "batch": 64},
    {"E": 8, "H": 64, "lr": 3e-3, "l2": 1e-4, "epochs": 30, "batch": 64},
    {"E": 16, "H": 0, "lr": 3e-3, "l2": 1e-4, "epochs": 30, "batch": 64},
    {"E": 16, "H": 32, "lr": 3e-3, "l2": 1e-4, "epochs": 30, "batch": 64},
    {"E": 16, "H": 64, "lr": 3e-3, "l2": 1e-4, "epochs": 30, "batch": 64},
    {"E": 16, "H": 128, "lr": 1e-3, "l2": 1e-4, "epochs": 30, "batch": 64},
    {"E": 32, "H": 0, "lr": 3e-3, "l2": 1e-4, "epochs": 30, "batch": 64},
    {"E": 32, "H": 32, "lr": 3e-3, "l2": 1e-4, "epochs": 30, "batch": 64},
    {"E": 32, "H": 64, "lr": 1e-3, "l2": 1e-4, "epochs": 30, "batch": 64},
]
SEED = 12345
MAX_EPOCHS_FULL = 60
SAMPLES_FULL = 600000

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(d, E, H, C, rng):
    # embeddings: d x 256 x E
    emb = (rng.uniform(-0.1, 0.1, (d, 256, E))).astype(np.float32)
    inp_dim = d * E
    if H:
        W1 = (rng.uniform(-1, 1, (inp_dim, H)) * math.sqrt(6.0 / inp_dim)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        return emb, W1, b1, W2, b2
    else:
        W1 = (rng.uniform(-1, 1, (inp_dim, C)) * math.sqrt(6.0 / inp_dim)).astype(np.float32)
        b1 = np.zeros(C, np.float32)
        return emb, W1, b1, None, None

def forward(emb, W1, b1, W2, b2, X, H):
    n, d = X.shape
    E = emb.shape[2]
    # concatenate embeddings
    inp = np.empty((n, d * E), dtype=np.float32)
    for j in range(d):
        inp[:, j*E:(j+1)*E] = emb[j, X[:, j]]
    if H:
        hidden = inp @ W1 + b1
        np.maximum(hidden, 0, out=hidden)  # ReLU in-place
        logits = hidden @ W2 + b2
        return logits, inp, hidden
    else:
        logits = inp @ W1 + b1
        return logits, inp, None

def loss_and_grad(logits, y, inp, hidden, W1, b1, W2, b2, H, l2):
    n = logits.shape[0]
    # softmax + cross-entropy gradient
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    grad_logits = probs / n  # (n, C)
    # L2 regularization gradients
    grad_W2 = hidden.T @ grad_logits + l2 * W2 if H else None
    grad_b2 = grad_logits.sum(axis=0) if H else None
    if H:
        grad_hidden = grad_logits @ W2.T
        grad_hidden[hidden <= 0] = 0.0  # ReLU derivative
        grad_W1 = inp.T @ grad_hidden + l2 * W1
        grad_b1 = grad_hidden.sum(axis=0)
    else:
        grad_W1 = inp.T @ grad_logits + l2 * W1
        grad_b1 = grad_logits.sum(axis=0)
    return grad_W1, grad_b1, grad_W2, grad_b2

def adam_update(params, grads, state, t, lr):
    for i, (p, gr) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= 0.9; m += 0.1 * gr
        v *= 0.999; v += 0.001 * gr * gr
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

def train_loop(X, y, d, C, cfg, rng, epochs, batch, is_full=False):
    E, H, lr, l2 = cfg["E"], cfg["H"], cfg["lr"], cfg["l2"]
    emb, W1, b1, W2, b2 = init_params(d, E, H, C, rng)
    params = [W1, b1] if H == 0 else [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = X.shape[0]
    t = 0
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb, yb = X[idx], y[idx]
            logits, inp, hidden = forward(emb, W1, b1, W2, b2, xb, H)
            grads = loss_and_grad(logits, yb, inp, hidden, W1, b1, W2, b2, H, l2)
            t += 1
            adam_update(params, grads, state, t, lr)
    return emb, W1, b1, W2, b2

def evaluate(emb, W1, b1, W2, b2, X, y, H):
    logits, _, _ = forward(emb, W1, b1, W2, b2, X, H)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # tuning split: last 20%
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_cfg, best_acc = None, -1.0
    for cfg in GRID:
        # deterministic seed per config
        cfg_rng = np.random.default_rng(SEED + hash(tuple(sorted(cfg.items()))) % 2**32)
        emb, W1, b1, W2, b2 = train_loop(X_train, y_train, d, C, cfg, cfg_rng, cfg["epochs"], cfg["batch"])
        acc = evaluate(emb, W1, b1, W2, b2, X_val, y_val, cfg["H"])
        if acc > best_acc:
            best_acc, best_cfg = acc, cfg
    print(f"Best config: {best_cfg}, val acc: {best_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best config
    full_rng = np.random.default_rng(SEED)
    epochs_full = min(MAX_EPOCHS_FULL, math.ceil(SAMPLES_FULL / n))
    emb, W1, b1, W2, b2 = train_loop(X, y, d, C, best_cfg, full_rng, epochs_full, best_cfg["batch"], is_full=True)

    # Save weights
    E, H = best_cfg["E"], best_cfg["H"]
    magic = 0x504F534D  # "POSM"
    header = struct.pack("<5i", magic, d, E, H, C)
    # embeddings: d * 256 * E floats
    emb_flat = emb.transpose(1, 0, 2).reshape(-1)  # (256, d, E) -> but we want d,256,E contiguous? We'll store as d,256,E
    # Actually we stored emb as (d, 256, E). Flatten in that order.
    emb_bytes = emb.astype("<f4").tobytes()
    W1_bytes = W1.astype("<f4").tobytes()
    b1_bytes = b1.astype("<f4").tobytes()
    out = header + emb_bytes + W1_bytes + b1_bytes
    if H:
        W2_bytes = W2.astype("<f4").tobytes()
        b2_bytes = b2.astype("<f4").tobytes()
        out += W2_bytes + b2_bytes
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-posmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output: one byte class index.
 * Weights format: magic 0x504F534D, d, E, H, C; float32 emb[d][256][E], W1[(d*E)][H], b1[H], (W2[H][C], b2[C] if H>0) else W1[(d*E)][C], b1[C]. */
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
    if (nw < 20 || hd[0] != 0x504F534D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H < 0) { fprintf(stderr, "bad header values\n"); return 3; }
    int inp_dim = d * E;
    long expected = 20L + 4L * ((long)d * 256 * E + (long)inp_dim * (H ? H : C) + (H ? H : C) + (H ? (long)H * C + C : 0));
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)inp_dim * (H ? H : C);
    const float *W2 = H ? b1 + H : NULL;
    const float *b2 = H ? W2 + (long)H * C : NULL;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *inp_vec = (float *)malloc(sizeof(float) * inp_dim);
    float *hidden = H ? (float *)malloc(sizeof(float) * H) : NULL;
    float *logits = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Build concatenated embedding vector
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(inp_vec + j * E, e, E * sizeof(float));
        }
        // First layer
        if (H) {
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int idx = 0; idx < inp_dim; idx++) sum += inp_vec[idx] * W1[(long)idx * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;  // ReLU
            }
            // Output layer
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
                logits[c] = sum;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int idx = 0; idx < inp_dim; idx++) sum += inp_vec[idx] * W1[(long)idx * C + c];
                logits[c] = sum;
            }
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```