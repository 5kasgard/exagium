```hypothesis
We propose "label-deepmlp": a deep MLP with per-position byte embeddings and two hidden ReLU layers. It should beat Kneser-Ney because distributed embeddings capture character similarities and deeper non-linearities model complex context interactions beyond n-gram counts. If dev accuracy ≤ 0.5157, it shows that for 16-byte context, classical n-gram interpolation remains superior to this neural architecture.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed seeds for reproducibility
SEED = 1
# Hyperparameter grid for tuning on last 20% of train.in
GRID = [
    {"D": 16, "H1": 64, "H2": 64, "lr": 1e-3, "epochs": 30},
    {"D": 16, "H1": 128, "H2": 128, "lr": 1e-3, "epochs": 30},
    {"D": 32, "H1": 64, "H2": 64, "lr": 1e-3, "epochs": 30},
    {"D": 32, "H1": 128, "H2": 128, "lr": 1e-3, "epochs": 30},
    {"D": 16, "H1": 64, "H2": 64, "lr": 3e-3, "epochs": 30},
    {"D": 16, "H1": 128, "H2": 128, "lr": 3e-3, "epochs": 30},
    {"D": 32, "H1": 64, "H2": 64, "lr": 3e-3, "epochs": 30},
    {"D": 32, "H1": 128, "H2": 128, "lr": 3e-3, "epochs": 30},
]
BATCH = 64
L2 = 1e-4
FINAL_EPOCHS = 50
MAGIC = 0x44454550  # 'DEEP' in little-endian


def read_records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(logits, y):
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def train_model(X, y, X_val, y_val, cfg, rng):
    n, d = X.shape
    C = 65
    D, H1, H2 = cfg["D"], cfg["H1"], cfg["H2"]
    lr = cfg["lr"]
    epochs = cfg["epochs"]

    # Initialize weights
    # Embeddings: (d, 256, D)
    scale = math.sqrt(6.0 / 256)
    emb = rng.uniform(-scale, scale, (d, 256, D)).astype(np.float32)
    # Layer 1: (d*D, H1)
    scale1 = math.sqrt(6.0 / (d * D))
    W1 = rng.uniform(-scale1, scale1, (d * D, H1)).astype(np.float32)
    b1 = np.zeros(H1, np.float32)
    # Layer 2: (H1, H2)
    scale2 = math.sqrt(6.0 / H1)
    W2 = rng.uniform(-scale2, scale2, (H1, H2)).astype(np.float32)
    b2 = np.zeros(H2, np.float32)
    # Output: (H2, C)
    scale3 = math.sqrt(6.0 / H2)
    W3 = rng.uniform(-scale3, scale3, (H2, C)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2, W3, b3]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(X_batch):
        # X_batch: (batch, d)
        batch = X_batch.shape[0]
        # Embedding lookup and concatenation
        emb_concat = np.empty((batch, d * D), np.float32)
        for p in range(d):
            emb_concat[:, p * D:(p + 1) * D] = emb[p, X_batch[:, p]]
        h1 = np.maximum(emb_concat @ W1 + b1, 0)
        h2 = np.maximum(h1 @ W2 + b2, 0)
        logits = h2 @ W3 + b3
        return logits, h2, h1, emb_concat

    def loss_grad(logits, y_batch):
        # Softmax cross-entropy gradient
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_batch)), y_batch] -= 1.0
        return probs.astype(np.float32) / len(y_batch)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logits, h2, h1, emb_concat = forward(Xb)
            g = loss_grad(logits, yb)  # (batch, C)

            # Backprop
            # Output layer
            grad_W3 = h2.T @ g + L2 * W3
            grad_b3 = g.sum(axis=0)
            gh2 = g @ W3.T

            # Layer 2 ReLU
            gh2[h2 == 0] = 0
            grad_W2 = h1.T @ gh2 + L2 * W2
            grad_b2 = gh2.sum(axis=0)
            gh1 = gh2 @ W2.T

            # Layer 1 ReLU
            gh1[h1 == 0] = 0
            grad_W1 = emb_concat.T @ gh1 + L2 * W1
            grad_b1 = gh1.sum(axis=0)
            g_emb_concat = gh1 @ W1.T  # (batch, d*D)

            # Embeddings
            grad_emb = np.zeros_like(emb)
            for p in range(d):
                bytes_p = Xb[:, p]
                for i in range(BATCH):
                    grad_emb[p, bytes_p[i]] += g_emb_concat[i, p * D:(p + 1) * D]
            grad_emb += L2 * emb

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Validation accuracy
    logits_val, _, _, _ = forward(X_val)
    val_acc = accuracy(logits_val, y_val)
    return val_acc, params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(read_records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in read_records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    val_size = n // 5
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_cfg = None
    best_params = None

    for cfg in GRID:
        # Use a deterministic sub-seed for each config
        cfg_rng = np.random.default_rng(SEED + hash(tuple(cfg.items())) % 2**32)
        acc, params = train_model(X_train, y_train, X_val, y_val, cfg, cfg_rng)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = params

    # Retrain on full data with best config
    final_rng = np.random.default_rng(SEED + 12345)
    _, final_params = train_model(X, y, X_val, y_val, best_cfg, final_rng)
    # Train for more epochs
    # We'll just continue training from the tuned weights for FINAL_EPOCHS more epochs
    # But to keep it simple, we retrain from scratch with FINAL_EPOCHS
    final_cfg = {**best_cfg, "epochs": FINAL_EPOCHS}
    _, final_params = train_model(X, y, X_val, y_val, final_cfg, final_rng)

    emb, W1, b1, W2, b2, W3, b3 = final_params
    d, D = emb.shape[0], emb.shape[2]
    H1, H2, C = W1.shape[1], W2.shape[1], W3.shape[1]

    # Pack weights
    header = struct.pack("<6i", MAGIC, d, D, H1, H2, C)
    out = header
    out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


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
    if (nw < 24 || hd[0] != 0x44454550) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H1 = hd[3], H2 = hd[4], C = hd[5];
    long expected = 24
        + 4L * d * 256 * D
        + 4L * d * D * H1
        + 4L * H1
        + 4L * H1 * H2
        + 4L * H2
        + 4L * H2 * C
        + 4L * C;
    if (C < 1 || C > 256 || nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *W1 = emb + (long)d * 256 * D;
    const float *b1 = W1 + (long)d * D * H1;
    const float *W2 = b1 + H1;
    const float *b2 = W2 + (long)H1 * H2;
    const float *W3 = b2 + H2;
    const float *b3 = W3 + (long)H2 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_concat = malloc(sizeof(float) * d * D);
    float *h1 = malloc(sizeof(float) * H1);
    float *h2 = malloc(sizeof(float) * H2);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding concatenation
        for (int p = 0; p < d; p++) {
            const float *e = emb + ((long)p * 256 + xi[p]) * D;
            memcpy(emb_concat + p * D, e, D * sizeof(float));
        }

        // Layer 1: h1 = relu(emb_concat @ W1 + b1)
        for (int j = 0; j < H1; j++) {
            float sum = b1[j];
            for (int k = 0; k < d * D; k++) sum += emb_concat[k] * W1[(long)k * H1 + j];
            h1[j] = sum > 0 ? sum : 0;
        }

        // Layer 2: h2 = relu(h1 @ W2 + b2)
        for (int j = 0; j < H2; j++) {
            float sum = b2[j];
            for (int k = 0; k < H1; k++) sum += h1[k] * W2[(long)k * H2 + j];
            h2[j] = sum > 0 ? sum : 0;
        }

        // Output: logits = h2 @ W3 + b3
        for (int j = 0; j < C; j++) {
            float sum = b3[j];
            for (int k = 0; k < H2; k++) sum += h2[k] * W3[(long)k * C + j];
            logits[j] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb_concat); free(h1); free(h2); free(logits);
    return 0;
}
```