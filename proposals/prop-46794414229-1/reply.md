```hypothesis
Family: label-embedding-mlp. Learns a position-specific embedding (size E) for each of the 16 context bytes,
concatenates them (16*E features), passes through one ReLU hidden layer (size H), then a linear output (65 classes).
This compresses the one-hot representation (label-linear uses E=256 implicitly) and shares statistical strength across
similar bytes, which should improve generalization on the small tinyshakespeare training set. Hyperparameters (E, H,
learning rate) are chosen on the last 20% tuning split, then the model is retrained on all data. Expected to beat
label-linear's 0.3375 dev accuracy. Failure would mean the linear one-hot model is already optimal for this context
length, or that the embedding dimension needs to be larger than we can afford.
```

```python
"""label-embedding-mlp: position-specific byte embeddings + one ReLU layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. Chooses E, H, lr on last 20% of train.in (file order),
then trains on all data. Weights format: magic, d, E, H, C; embeddings[d][256][E]; W1[d*E][H]; b1[H];
W2[H][C]; b2[C] (all float32 little-endian)."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
EPOCHS = 30
SAMPLES = 600000  # max samples per epoch? not used directly
MAX_EPOCHS = 100

# Hyperparameter grid for tuning split
GRID = [
    {"E": 4, "H": 32, "lr": 1e-3},
    {"E": 4, "H": 64, "lr": 1e-3},
    {"E": 8, "H": 32, "lr": 1e-3},
    {"E": 8, "H": 64, "lr": 1e-3},
    {"E": 8, "H": 128, "lr": 1e-3},
    {"E": 16, "H": 64, "lr": 1e-3},
    {"E": 16, "H": 128, "lr": 1e-3},
    {"E": 4, "H": 32, "lr": 3e-3},
    {"E": 8, "H": 64, "lr": 3e-3},
    {"E": 16, "H": 128, "lr": 3e-3},
]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(params, X, y, d, E, H, C):
    """Compute accuracy on given data."""
    emb, W1, b1, W2, b2 = params
    n = X.shape[0]
    correct = 0
    for s in range(0, n, BATCH):
        idx = slice(s, min(s + BATCH, n))
        xb = X[idx]
        yb = y[idx]
        # embed
        concat = np.zeros((xb.shape[0], d * E), dtype=np.float32)
        for pos in range(d):
            concat[:, pos * E:(pos + 1) * E] = emb[pos, xb[:, pos]]
        # hidden
        hidden = np.maximum(concat @ W1 + b1, 0)
        # output
        logits = hidden @ W2 + b2
        pred = logits.argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / n


def train_model(X_train, y_train, X_tune, y_tune, d, C, E, H, lr, epochs, rng):
    """Train and return (params, tune_acc)."""
    # Initialize parameters
    emb = rng.uniform(-0.1, 0.1, (d, 256, E)).astype(np.float32)
    W1 = rng.uniform(-0.1, 0.1, (d * E, H)).astype(np.float32) * math.sqrt(2.0 / (d * E))
    b1 = np.zeros(H, np.float32)
    W2 = rng.uniform(-0.1, 0.1, (H, C)).astype(np.float32) * math.sqrt(2.0 / H)
    b2 = np.zeros(C, np.float32)
    params = [emb, W1, b1, W2, b2]

    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    n = X_train.shape[0]
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_train[idx]
            yb = y_train[idx]
            bs = xb.shape[0]

            # Forward
            concat = np.zeros((bs, d * E), dtype=np.float32)
            for pos in range(d):
                concat[:, pos * E:(pos + 1) * E] = emb[pos, xb[:, pos]]
            pre_hidden = concat @ W1 + b1
            hidden = np.maximum(pre_hidden, 0)
            logits = hidden @ W2 + b2

            # Loss gradient (cross-entropy)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            probs /= bs  # gradient of loss w.r.t logits

            # Backprop
            grad_W2 = hidden.T @ probs
            grad_b2 = probs.sum(axis=0)
            grad_hidden = probs @ W2.T
            grad_hidden[pre_hidden <= 0] = 0.0  # ReLU derivative
            grad_W1 = concat.T @ grad_hidden
            grad_b1 = grad_hidden.sum(axis=0)
            # Embedding gradients
            grad_emb = np.zeros_like(emb)
            for pos in range(d):
                np.add.at(grad_emb[pos], xb[:, pos], grad_hidden[:, pos * E:(pos + 1) * E])

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    tune_acc = accuracy(params, X_tune, y_tune, d, E, H, C)
    return params, tune_acc


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Tuning split: last 20% in file order
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    rng = np.random.default_rng(SEED)

    best_acc = -1.0
    best_params = None
    best_cfg = None

    for cfg in GRID:
        E, H, lr = cfg["E"], cfg["H"], cfg["lr"]
        params, acc = train_model(X_train, y_train, X_tune, y_tune, d, C, E, H, lr, EPOCHS, rng)
        if acc > best_acc:
            best_acc = acc
            best_params = params
            best_cfg = cfg
        print(f"E={E} H={H} lr={lr} -> tune acc={acc:.4f}")

    print(f"Best: E={best_cfg['E']} H={best_cfg['H']} lr={best_cfg['lr']} acc={best_acc:.4f}")

    # Retrain on full data with best config
    E, H, lr = best_cfg["E"], best_cfg["H"], best_cfg["lr"]
    final_params, _ = train_model(X, y, X_tune, y_tune, d, C, E, H, lr, EPOCHS, rng)
    emb, W1, b1, W2, b2 = final_params

    # Write weights.bin
    magic = 0x454D4244  # "EMBD" in little-endian
    header = struct.pack("<5i", magic, d, E, H, C)
    out = bytearray()
    out += header
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-embedding-mlp inference: ./infer weights.bin in.rec N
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
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * E + (long)d * E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + (long)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup and concatenation
        for (int p = 0; p < d; p++) {
            const float *e = emb + ((long)p * 256 + xi[p]) * E;
            memcpy(concat + p * E, e, E * sizeof(float));
        }

        // Hidden layer: ReLU(concat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < d * E; j++) sum += concat[j] * W1[(long)j * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(concat); free(hidden); free(logits);
    if (x) free(x);
    return 0;
}
```