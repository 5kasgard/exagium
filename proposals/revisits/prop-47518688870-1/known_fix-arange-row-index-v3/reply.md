```hypothesis
We propose "label-emb-mlp": position-specific byte embeddings (16×256×D) followed by one ReLU hidden layer (H units) and a linear output layer (65 classes). The embedding bottleneck forces distributed character representations, while the hidden layer captures non-linear n-gram interactions. This should beat Kneser-Ney (0.5157) because embeddings share statistical strength across positions and the MLP models higher-order combinations that count-based smoothing misses. If dev accuracy stays ≤0.5157, the bottleneck is too restrictive or the data too small for neural generalization to surpass smoothed n-grams.
```

```python
"""label-emb-mlp: position-specific embeddings + 1 ReLU layer.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys
import numpy as np

# Hyperparameter grid (tuned on last 20% of train.in)
GRID = [
    {"D": 8,  "H": 32,  "lr": 3e-3, "l2": 1e-4, "epochs": 30, "batch": 128},
    {"D": 16, "H": 64,  "lr": 3e-3, "l2": 1e-4, "epochs": 30, "batch": 128},
    {"D": 32, "H": 128, "lr": 1e-3, "l2": 1e-5, "epochs": 40, "batch": 256},
]
SEED = 1
MAGIC = 0x454D424D  # 'EMBM' little-endian


def read_records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)


def train_model(X, y, val_X, val_y, cfg, rng):
    n, d = X.shape
    C = 65
    D, H = cfg["D"], cfg["H"]
    lr, l2 = cfg["lr"], cfg["l2"]
    epochs, batch = cfg["epochs"], cfg["batch"]

    # Initialize embeddings: d x 256 x D
    emb = rng.uniform(-0.1, 0.1, (d, 256, D)).astype(np.float32)
    # First layer: (d*D) -> H
    W1 = rng.uniform(-1, 1, (d * D, H)).astype(np.float32) * math.sqrt(6.0 / (d * D))
    b1 = np.zeros(H, np.float32)
    # Output layer: H -> C
    W2 = rng.uniform(-1, 1, (H, C)).astype(np.float32) * math.sqrt(6.0 / H)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def forward(X_batch):
        # X_batch: (B, d) uint8
        B = X_batch.shape[0]
        # Embedding lookup: (B, d, D)
        emb_seq = emb[np.arange(d), X_batch.T].transpose(1, 0, 2)  # (B, d, D)
        flat = emb_seq.reshape(B, d * D)  # (B, d*D)
        h = flat @ W1 + b1
        h = np.maximum(h, 0)  # ReLU
        logits = h @ W2 + b2
        return logits, h, flat

    def softmax_cross_entropy(logits, y_batch):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y_batch)), y_batch] + 1e-12).mean()
        grad = probs.copy()
        grad[np.arange(len(y_batch)), y_batch] -= 1.0
        grad /= len(y_batch)
        return loss, grad

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            Xb, yb = X[idx], y[idx]
            logits, h, flat = forward(Xb)
            loss, dlogits = softmax_cross_entropy(logits, yb)

            # Backprop
            dW2 = h.T @ dlogits + l2 * W2
            db2 = dlogits.sum(0)
            dh = dlogits @ W2.T
            dh[h <= 0] = 0  # ReLU grad
            dW1 = flat.T @ dh + l2 * W1
            db1 = dh.sum(0)
            dflat = dh @ W1.T  # (B, d*D)
            # Embedding gradients
            demb = np.zeros_like(emb)
            dflat_reshaped = dflat.reshape(Xb.shape[0], d, D)
            for j in range(d):
                # Xb[:, j] are byte indices
                np.add.at(demb[j], Xb[:, j], dflat_reshaped[:, j])
            demb += l2 * emb

            grads = [demb, dW1, db1, dW2, db2]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * g * g
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    # Validation accuracy
    val_logits, _, _ = forward(val_X)
    val_pred = val_logits.argmax(axis=1)
    return accuracy(val_y, val_pred), params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(read_records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in read_records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    assert d == 16

    # Split: last 20% for tuning
    n = len(X)
    split = int(0.8 * n)
    train_X, val_X = X[:split], X[split:]
    train_y, val_y = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc, best_cfg, best_params = -1, None, None

    for cfg in GRID:
        # Use a fixed seed per config for reproducibility
        cfg_rng = np.random.default_rng(SEED + hash(str(cfg)) % 2**32)
        acc, params = train_model(train_X, train_y, val_X, val_y, cfg, cfg_rng)
        if acc > best_acc:
            best_acc, best_cfg, best_params = acc, cfg, params

    # Retrain on full data with best config
    full_rng = np.random.default_rng(SEED + 12345)
    _, final_params = train_model(X, y, val_X, val_y, best_cfg, full_rng)  # val unused but needed for func signature
    emb, W1, b1, W2, b2 = final_params

    # Pack weights: magic, d, D, H, C, then arrays
    D, H = best_cfg["D"], best_cfg["H"]
    C = 65
    header = struct.pack("<5i", MAGIC, d, D, H, C)
    # Embeddings: d * 256 * D floats (row-major: position, byte, dim)
    emb_bytes = emb.astype("<f4").tobytes()
    W1_bytes = W1.astype("<f4").tobytes()
    b1_bytes = b1.astype("<f4").tobytes()
    W2_bytes = W2.astype("<f4").tobytes()
    b2_bytes = b2.astype("<f4").tobytes()
    out = header + emb_bytes + W1_bytes + b1_bytes + W2_bytes + b2_bytes
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-emb-mlp inference: ./infer weights.bin in.rec N
 * Input: 16-byte records. Output: 1-byte class index records. */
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
    const int32_t MAGIC = 0x454D424D;
    if (nw < 20 || hd[0] != MAGIC) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }

    // Expected weight size: header(20) + emb(d*256*D) + W1(d*D*H) + b1(H) + W2(H*C) + b2(C)
    long expected = 20L + 4L * ((long)d * 256 * D + (long)d * D * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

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

        // Embedding lookup + concatenation
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * D;
            memcpy(concat + j * D, e, D * sizeof(float));
        }

        // Hidden layer: ReLU(concat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int idx = 0; idx < d * D; idx++) sum += concat[idx] * W1[(long)idx * H + h];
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
    return 0;
}
```