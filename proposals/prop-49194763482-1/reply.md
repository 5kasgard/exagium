```hypothesis
We propose "label-mlp-concat": a two-layer MLP with position-specific embeddings concatenated before the hidden layer. This allows the hidden units to model interactions between context positions, which n-grams capture only via explicit counts. With 16-byte context and 65 classes, a modest embedding dim (D=16) and hidden size (H=256) should fit in cache and exceed Kneser-Ney's 0.5157 dev accuracy. If dev accuracy stays ≤0.5157, the model either overfits the small training set or the n-gram's smoothing is fundamentally better for this data.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid for tuning split
GRID = [
    {"D": 8,  "H": 128, "lr": 1e-3, "l2": 1e-4},
    {"D": 16, "H": 256, "lr": 1e-3, "l2": 1e-4},
    {"D": 16, "H": 256, "lr": 3e-3, "l2": 1e-4},
    {"D": 32, "H": 256, "lr": 1e-3, "l2": 1e-4},
]
SEED = 1
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_weights(d, D, H, C, rng):
    # embeddings: [d, 256, D]
    emb = rng.uniform(-1, 1, (d, 256, D)).astype(np.float32) * math.sqrt(6.0 / (256 + D))
    # W1: [d*D, H]
    W1 = rng.uniform(-1, 1, (d * D, H)).astype(np.float32) * math.sqrt(6.0 / (d * D))
    b1 = np.zeros(H, np.float32)
    # W2: [H, C]
    W2 = rng.uniform(-1, 1, (H, C)).astype(np.float32) * math.sqrt(6.0 / H)
    b2 = np.zeros(C, np.float32)
    return emb, W1, b1, W2, b2

def forward(X, emb, W1, b1, W2, b2):
    n, d = X.shape
    D = emb.shape[2]
    # gather embeddings
    cat = np.empty((n, d * D), np.float32)
    for j in range(d):
        cat[:, j*D:(j+1)*D] = emb[j, X[:, j]]
    h = cat @ W1 + b1
    h = np.maximum(h, 0)
    logits = h @ W2 + b2
    return logits, h, cat

def loss_and_grad(X, y, emb, W1, b1, W2, b2, l2):
    n = X.shape[0]
    logits, h, cat = forward(X, emb, W1, b1, W2, b2)
    # softmax + cross entropy
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    probs /= n
    # gradients
    dW2 = h.T @ probs + l2 * W2
    db2 = probs.sum(axis=0)
    dh = probs @ W2.T
    dh[h == 0] = 0
    dW1 = cat.T @ dh + l2 * W1
    db1 = dh.sum(axis=0)
    dcat = dh @ W1.T
    # scatter dcat to embeddings
    demb = np.zeros_like(emb)
    D = emb.shape[2]
    for j in range(X.shape[1]):
        dj = dcat[:, j*D:(j+1)*D]
        np.add.at(demb[j], X[:, j], dj)
    loss = -np.log(np.maximum(probs[np.arange(n), y] + 1.0/n, 1e-12)).mean()
    return loss, demb, dW1, db1, dW2, db2

def train_model(X, y, D, H, lr, l2, epochs, batch_size, rng):
    n, d = X.shape
    C = 65
    emb, W1, b1, W2, b2 = init_weights(d, D, H, C, rng)
    # Adam state
    params = [emb, W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    steps_per_epoch = max(1, n // batch_size)
    total_steps = epochs * steps_per_epoch
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s+batch_size]
            Xb, yb = X[idx], y[idx]
            loss, demb, dW1, db1, dW2, db2 = loss_and_grad(Xb, yb, emb, W1, b1, W2, b2, l2)
            grads = [demb, dW1, db1, dW2, db2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return emb, W1, b1, W2, b2

def accuracy(X, y, emb, W1, b1, W2, b2):
    logits, _, _ = forward(X, emb, W1, b1, W2, b2)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def save_weights(path, d, D, H, C, emb, W1, b1, W2, b2):
    magic = 0x4C424D32  # "MLB2"
    with open(path, "wb") as f:
        f.write(struct.pack("<5i", magic, d, D, H, C))
        f.write(emb.astype("<f4").tobytes())
        f.write(W1.astype("<f4").tobytes())
        f.write(b1.astype("<f4").tobytes())
        f.write(W2.astype("<f4").tobytes())
        f.write(b2.astype("<f4").tobytes())

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = len(X)
    split = int(0.8 * n)
    rng = np.random.default_rng(SEED)

    # Grid search on tuning split
    best_acc = -1
    best_hp = None
    best_weights = None
    for hp in GRID:
        rng_hp = np.random.default_rng(SEED + hash(str(hp)) % 2**32)
        epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / split))
        emb, W1, b1, W2, b2 = train_model(X[:split], y[:split], hp["D"], hp["H"], hp["lr"], hp["l2"], epochs, BATCH, rng_hp)
        acc = accuracy(X[split:], y[split:], emb, W1, b1, W2, b2)
        if acc > best_acc:
            best_acc = acc
            best_hp = hp
            best_weights = (emb, W1, b1, W2, b2)

    # Retrain on full data with best hyperparameters
    rng_full = np.random.default_rng(SEED)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    emb, W1, b1, W2, b2 = train_model(X, y, best_hp["D"], best_hp["H"], best_hp["lr"], best_hp["l2"], epochs, BATCH, rng_full)

    save_weights(sys.argv[4], d, best_hp["D"], best_hp["H"], C, emb, W1, b1, W2, b2)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 20 || hd[0] != 0x4C424D32) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (16L * 256 * D + 16L * D * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + 16L * 256 * D;
    const float *b1 = W1 + 16L * D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *cat = malloc(sizeof(float) * 16 * D);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // concatenate embeddings
        for (int j = 0; j < 16; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * D;
            memcpy(cat + j * D, e, D * sizeof(float));
        }
        // hidden = ReLU(cat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int c = 0; c < 16 * D; c++) sum += cat[c] * W1[(long)c * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // logits = hidden * W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```