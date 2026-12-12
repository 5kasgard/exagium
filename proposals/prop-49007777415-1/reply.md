```hypothesis
Family: char-embed-mlp (character embedding MLP). Uses position-specific character embeddings (16 positions × 256 bytes × D) followed by one ReLU hidden layer (H units) and a linear output layer (65 classes). Embeddings capture character similarities; position-specific embeddings model positional effects. This should beat Kneser-Ney (0.5157) because neural embeddings generalize better than count-based n-grams for longer contexts, and the hidden layer captures non-linear interactions. If dev accuracy ≤ 0.51, the model fails to improve over Kneser-Ney.
```

```python
"""Character embedding MLP for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports weights as: magic 0x4E4E5043, d, D, H, C; float32 embeddings[d][256][D], W1[d*D][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning (last 20% of train.in)
GRID = [
    {"D": 32, "H": 128, "lr": 1e-3},
    {"D": 32, "H": 256, "lr": 1e-3},
    {"D": 64, "H": 128, "lr": 1e-3},
    {"D": 64, "H": 256, "lr": 1e-3},
    {"D": 64, "H": 256, "lr": 3e-3},
]
SEED = 1
L2 = 1e-4
BATCH = 64
TUNE_EPOCHS = 10
FINAL_EPOCHS = 30
SAMPLES_PER_EPOCH = 600000  # not used directly; we use epochs


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def init_params(d, D, H, C, rng):
    # embeddings: d * 256 * D
    emb = (rng.uniform(-0.1, 0.1, (d, 256, D)) * math.sqrt(6.0 / (256 * D))).astype(np.float32)
    # W1: (d*D) x H
    W1 = (rng.uniform(-1, 1, (d * D, H)) * math.sqrt(6.0 / (d * D))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: H x C
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    return emb, W1, b1, W2, b2


def forward(emb, W1, b1, W2, b2, X):
    """X: (n, d) uint8. Returns logits (n, C), hidden (n, H), concat (n, d*D)"""
    n, d = X.shape
    D = emb.shape[2]
    H = W1.shape[1]
    # concat embeddings
    concat = np.empty((n, d * D), np.float32)
    for j in range(d):
        concat[:, j * D:(j + 1) * D] = emb[j, X[:, j]]
    # hidden layer
    hidden = concat @ W1 + b1
    np.maximum(hidden, 0, out=hidden)  # ReLU
    # output
    logits = hidden @ W2 + b2
    return logits, hidden, concat


def loss_and_grad(emb, W1, b1, W2, b2, X, y, L2):
    n, d = X.shape
    D = emb.shape[2]
    H = W1.shape[1]
    C = W2.shape[1]
    logits, hidden, concat = forward(emb, W1, b1, W2, b2, X)
    # softmax + cross-entropy gradient
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    probs /= n  # dL/dlogits
    # output layer gradients
    dW2 = hidden.T @ probs + L2 * W2
    db2 = probs.sum(axis=0)
    # hidden gradients
    dhidden = probs @ W2.T
    dhidden[hidden <= 0] = 0.0
    # W1 gradients
    dW1 = concat.T @ dhidden + L2 * W1
    db1 = dhidden.sum(axis=0)
    # concat gradients
    dconcat = dhidden @ W1.T
    # embedding gradients
    demb = np.zeros_like(emb)
    for j in range(d):
        idx = X[:, j]
        np.add.at(demb[j], idx, dconcat[:, j * D:(j + 1) * D])
    # loss
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    return loss, demb, dW1, db1, dW2, db2


def train_loop(X, y, emb, W1, b1, W2, b2, epochs, batch_size, lr, L2, rng):
    n = X.shape[0]
    params = [emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s + batch_size]
            Xb, yb = X[idx], y[idx]
            loss, demb, dW1, db1, dW2, db2 = loss_and_grad(emb, W1, b1, W2, b2, Xb, yb, L2)
            grads = [demb, dW1, db1, dW2, db2]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return emb, W1, b1, W2, b2


def evaluate(emb, W1, b1, W2, b2, X, y):
    logits, _, _ = forward(emb, W1, b1, W2, b2, X)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # split: last 20% for tuning
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_cfg = None
    best_params = None

    print("Tuning on validation set...", file=sys.stderr)
    for cfg in GRID:
        D, H, lr = cfg["D"], cfg["H"], cfg["lr"]
        emb, W1, b1, W2, b2 = init_params(d, D, H, C, rng)
        emb, W1, b1, W2, b2 = train_loop(X_train, y_train, emb, W1, b1, W2, b2,
                                         TUNE_EPOCHS, BATCH, lr, L2, rng)
        acc = evaluate(emb, W1, b1, W2, b2, X_val, y_val)
        print(f"  D={D} H={H} lr={lr} -> val acc={acc:.4f}", file=sys.stderr)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = (emb.copy(), W1.copy(), b1.copy(), W2.copy(), b2.copy())

    print(f"Best config: {best_cfg} with val acc {best_acc:.4f}", file=sys.stderr)
    # Retrain on full data with best config
    D, H, lr = best_cfg["D"], best_cfg["H"], best_cfg["lr"]
    emb, W1, b1, W2, b2 = init_params(d, D, H, C, rng)
    emb, W1, b1, W2, b2 = train_loop(X, y, emb, W1, b1, W2, b2,
                                     FINAL_EPOCHS, BATCH, lr, L2, rng)

    # Export weights
    magic = 0x4E4E5043  # 'CPNN'
    out = struct.pack("<5i", magic, d, D, H, C)
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)
    print(f"Written weights.bin ({len(out)} bytes)", file=sys.stderr)


if __name__ == "__main__":
    main()
```

```c
/* Character embedding MLP inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    if (nw < 20 || hd[0] != 0x4E4E5043) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L
        + (long)d * 256 * D * 4
        + (long)d * D * H * 4
        + (long)H * 4
        + (long)H * C * 4
        + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * D;
    const float *b1 = W1 + (long)d * D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *concat = malloc(sizeof(float) * d * D);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * D;
            memcpy(concat + j * D, e, D * sizeof(float));
        }
        // hidden layer
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int idx = 0; idx < d * D; idx++) sum += concat[idx] * W1[idx * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(concat); free(hidden); free(logits);
    return 0;
}
```