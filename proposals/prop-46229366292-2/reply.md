```hypothesis
Family: label-embed-mlp. Learns per-position byte embeddings (size E) followed by a one-hidden-layer ReLU MLP (size H). This captures pairwise character interactions better than linear models while keeping inference fast (two matrix multiplies). If after tuning on the last 20% of train the best validation accuracy does not exceed label-linear (0.3375), the approach fails.
```

```python
"""label-embed-mlp: per-position byte embeddings + one-hidden-layer ReLU MLP.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning on validation split (last 20% of train.in)
GRID = [
    {"E": 8, "H": 64, "LR": 3e-3, "L2": 1e-4},
    {"E": 8, "H": 128, "LR": 3e-3, "L2": 1e-4},
    {"E": 16, "H": 64, "LR": 3e-3, "L2": 1e-4},
    {"E": 16, "H": 128, "LR": 1e-3, "L2": 1e-3},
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


def train_model(X, y, d, C, cfg, rng, epochs, verbose=False):
    E, H, LR, L2 = cfg["E"], cfg["H"], cfg["LR"], cfg["L2"]
    n = X.shape[0]
    # Embeddings: [d, 256, E]
    emb = (rng.uniform(-1, 1, (d, 256, E)) * math.sqrt(6.0 / E)).astype(np.float32)
    # MLP: input dim = d*E
    in_dim = d * E
    W1 = (rng.uniform(-1, 1, (in_dim, H)) * math.sqrt(6.0 / in_dim)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(Xb):
        # Xb: [batch, d] uint8
        # Embedding lookup
        batch = Xb.shape[0]
        x_emb = np.zeros((batch, in_dim), np.float32)
        for j in range(d):
            x_emb[:, j*E:(j+1)*E] = emb[j, Xb[:, j]]
        h = x_emb @ W1 + b1
        h = np.maximum(h, 0)
        logits = h @ W2 + b2
        return logits, h, x_emb

    def backward(Xb, yb, logits, h, x_emb):
        batch = Xb.shape[0]
        # Softmax gradient
        P = np.exp(logits - logits.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(batch), yb] -= 1.0
        P /= batch  # dL/dlogits
        # Gradients for W2, b2
        gW2 = h.T @ P + L2 * W2
        gb2 = P.sum(0)
        # Gradient for h
        gh = P @ W2.T
        # ReLU
        gh *= (h > 0)
        # Gradients for W1, b1
        gW1 = x_emb.T @ gh + L2 * W1
        gb1 = gh.sum(0)
        # Gradient for embeddings
        g_emb = np.zeros_like(emb)
        gx_emb = gh @ W1.T  # [batch, in_dim]
        for j in range(d):
            np.add.at(g_emb[j], Xb[:, j], gx_emb[:, j*E:(j+1)*E])
        return [g_emb, gW1, gb1, gW2, gb2]

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            logits, h, x_emb = forward(Xb)
            grads = backward(Xb, yb, logits, h, x_emb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def eval_acc(X, y, params, d, C, E, H):
    n = X.shape[0]
    emb, W1, b1, W2, b2 = params
    in_dim = d * E
    correct = 0
    for s in range(0, n, 1024):
        Xb, yb = X[s:s+1024], y[s:s+1024]
        batch = Xb.shape[0]
        x_emb = np.zeros((batch, in_dim), np.float32)
        for j in range(d):
            x_emb[:, j*E:(j+1)*E] = emb[j, Xb[:, j]]
        h = np.maximum(x_emb @ W1 + b1, 0)
        logits = h @ W2 + b2
        pred = logits.argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    val_split = int(0.8 * n)
    X_train, y_train = X[:val_split], y[:val_split]
    X_val, y_val = X[val_split:], y[val_split:]

    rng = np.random.default_rng(SEED)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_train)))

    best_acc = -1
    best_cfg = None
    best_params = None
    for cfg in GRID:
        params = train_model(X_train, y_train, d, C, cfg, rng, epochs)
        acc = eval_acc(X_val, y_val, params, d, C, cfg["E"], cfg["H"])
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = params
    # Retrain on full data
    rng = np.random.default_rng(SEED)
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    final_params = train_model(X, y, d, C, best_cfg, rng, epochs_full)
    emb, W1, b1, W2, b2 = final_params
    E, H = best_cfg["E"], best_cfg["H"]
    # Pack weights.bin
    magic = 0x454D4244  # "EMBD"
    header = struct.pack("<5i", magic, d, E, H, C)
    # Embeddings [d, 256, E] -> flatten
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
/* label-embed-mlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=16). Output: one byte class index. */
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
    if (nw < 20 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long in_dim = (long)d * E;
    long expected = 20L + 4L * ((long)d * 256 * E + in_dim * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *W1 = emb + (long)d * 256 * E;
    const float *b1 = W1 + in_dim * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(sizeof(float) * in_dim);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * E;
            memcpy(x_emb + j * E, e, sizeof(float) * E);
        }
        // Hidden layer: ReLU(x_emb @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int id = 0; id < in_dim; id++) sum += x_emb[id] * W1[(long)id * H + h];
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
    return 0;
}
```