```hypothesis
Family: label-embed-mlp — a shallow neural net with per-position byte embeddings (D=8) followed by one ReLU hidden layer (H=64) and a linear output. Distributed representations capture cross-position interactions better than one-hot linear models and generalize better than fixed n-grams. If dev accuracy ≤ 0.52 the embeddings do not add sufficient value over Kneser-Ney.
```
```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameter grid for tuning split (last 20% of train.in in file order)
GRID = [
    {"D": 4, "H": 32, "lr": 3e-3, "epochs": 15},
    {"D": 8, "H": 64, "lr": 1e-3, "epochs": 15},
    {"D": 4, "H": 64, "lr": 3e-3, "epochs": 15},
    {"D": 8, "H": 32, "lr": 1e-3, "epochs": 15},
]
SEED = 1
BATCH = 64
L2 = 1e-4
FULL_EPOCHS = 30

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(d, D, H, C, rng):
    # embeddings: (d, 256, D)
    emb = (rng.normal(0, 1/math.sqrt(D), (d, 256, D))).astype(np.float32)
    # W1: (d*D, H), He init
    W1 = (rng.normal(0, math.sqrt(2.0/(d*D)), (d*D, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: (H, C), Xavier init
    W2 = (rng.normal(0, math.sqrt(2.0/(H+C)), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    return emb, W1, b1, W2, b2

def forward(emb, W1, b1, W2, b2, X, d, D, H):
    # X: (n, d) uint8
    n = X.shape[0]
    # Embedding lookup: (n, d, D)
    E = emb[np.arange(d), X]  # (n, d, D)
    flat = E.reshape(n, d*D)  # (n, d*D)
    hidden = np.maximum(flat @ W1 + b1, 0)  # (n, H)
    logits = hidden @ W2 + b2  # (n, C)
    return logits, hidden, flat

def loss_grad(logits, y):
    # logits (n, C), y (n,)
    n = logits.shape[0]
    max_log = logits.max(axis=1, keepdims=True)
    exp = np.exp(logits - max_log)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    probs /= n
    return probs.astype(np.float32)

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def train_one_config(X_tr, y_tr, X_val, y_val, cfg, rng):
    d = X_tr.shape[1]
    C = 65
    D, H, lr, epochs = cfg["D"], cfg["H"], cfg["lr"], cfg["epochs"]
    emb, W1, b1, W2, b2 = init_params(d, D, H, C, rng)
    # Adam state
    params = [emb, W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    n = X_tr.shape[0]
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, hidden, flat = forward(emb, W1, b1, W2, b2, xb, d, D, H)
            g_logits = loss_grad(logits, yb)
            # Backprop
            g_W2 = hidden.T @ g_logits + L2 * W2
            g_b2 = g_logits.sum(0)
            g_hidden = g_logits @ W2.T
            g_hidden[hidden <= 0] = 0
            g_W1 = flat.T @ g_hidden + L2 * W1
            g_b1 = g_hidden.sum(0)
            g_flat = g_hidden @ W1.T  # (BATCH, d*D)
            g_emb = np.zeros_like(emb)
            # g_flat is (BATCH, d*D) -> reshape to (BATCH, d, D)
            g_E = g_flat.reshape(-1, d, D)
            # Accumulate gradients per position and byte value
            for j in range(d):
                bytes_j = xb[:, j]  # (BATCH,)
                # For each sample, add g_E[sample, j, :] to g_emb[j, bytes_j[sample], :]
                np.add.at(g_emb[j], bytes_j, g_E[:, j, :])
            g_emb += L2 * emb
            grads = [g_emb, g_W1, g_b1, g_W2, g_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    # Validation accuracy
    val_logits, _, _ = forward(emb, W1, b1, W2, b2, X_val, d, D, H)
    acc = accuracy(val_logits, y_val)
    return acc, (emb, W1, b1, W2, b2)

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X_all.shape[1]
    C = card["classes"]
    n = X_all.shape[0]
    # Split: last 20% for tuning (by file order)
    split = int(0.8 * n)
    X_tr, X_val = X_all[:split], X_all[split:]
    y_tr, y_val = y_all[:split], y_all[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_cfg = None
    best_params = None
    for idx, cfg in enumerate(GRID):
        # Derive a seed per config for reproducibility
        cfg_rng = np.random.default_rng(SEED + idx + 1)
        acc, params = train_one_config(X_tr, y_tr, X_val, y_val, cfg, cfg_rng)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = params

    # Retrain on full data with best config
    full_rng = np.random.default_rng(SEED + 100)
    _, final_params = train_one_config(X_all, y_all, X_val, y_val, best_cfg, full_rng)
    # Train a bit longer on full data (already done in train_one_config with FULL_EPOCHS? Actually we used epochs from grid.
    # We'll do extra epochs here.
    emb, W1, b1, W2, b2 = final_params
    D, H = best_cfg["D"], best_cfg["H"]
    lr = best_cfg["lr"] * 0.5  # lower lr for fine-tuning
    params = [emb, W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for ep in range(FULL_EPOCHS):
        order = full_rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_all[idx], y_all[idx]
            logits, hidden, flat = forward(emb, W1, b1, W2, b2, xb, d, D, H)
            g_logits = loss_grad(logits, yb)
            g_W2 = hidden.T @ g_logits + L2 * W2
            g_b2 = g_logits.sum(0)
            g_hidden = g_logits @ W2.T
            g_hidden[hidden <= 0] = 0
            g_W1 = flat.T @ g_hidden + L2 * W1
            g_b1 = g_hidden.sum(0)
            g_flat = g_hidden @ W1.T
            g_emb = np.zeros_like(emb)
            g_E = g_flat.reshape(-1, d, D)
            for j in range(d):
                bytes_j = xb[:, j]
                np.add.at(g_emb[j], bytes_j, g_E[:, j, :])
            g_emb += L2 * emb
            grads = [g_emb, g_W1, g_b1, g_W2, g_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, D, H, C, then embeddings (d*256*D), W1 (d*D*H), b1 (H), W2 (H*C), b2 (C)
    magic = 0x4C454D31  # "LEM1"
    emb, W1, b1, W2, b2 = params
    out = struct.pack("<5i", magic, d, D, H, C)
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
/* label-embed-mlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format: magic(0x4C454D31), d, D, H, C (int32 each),
 *   embeddings[d][256][D] (float32), W1[d*D][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 20 || hd[0] != 0x4C454D31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || D <= 0 || H <= 0) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * D + (long)d * D * H + H + (long)H * C + C);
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
    unsigned char best;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup and concatenation
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * D;
            memcpy(concat + j * D, e, sizeof(float) * D);
        }

        // Hidden layer: ReLU(concat * W1 + b1)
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
        best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```