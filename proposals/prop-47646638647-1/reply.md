```hypothesis
We propose label-embmlp: per-position byte embeddings (E=8) concatenated, one ReLU hidden layer (H=64), and a linear output. This captures positional character interactions more efficiently than n-grams or one-hot linear models. The embedding lookup tables are precomputed into a single d×256×H table for fast inference. If dev accuracy ≤ 0.5157, the method does not beat label-kn.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning split (last 20% of train.in)
GRID = [(8, 64), (16, 64), (8, 128), (16, 128)]  # (E, H)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x454D4231  # "EMB1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_model(X, y, d, C, E, H, rng, n_samples, max_epochs):
    n, _ = X.shape
    # Embeddings: d x 256 x E
    emb = (rng.uniform(-0.1, 0.1, (d, 256, E))).astype(np.float32)
    # W1: (d*E) x H
    W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: H x C
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Precompute slice indices for W1
    W1_slices = [(j * E, (j + 1) * E) for j in range(d)]

    for _ in range(min(max_epochs, math.ceil(n_samples / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = len(yb)

            # Forward
            # Embedding lookup: for each position j, get emb[j, xb[:, j]] -> (bs, E)
            # Concatenate to (bs, d*E)
            x_emb = np.concatenate([emb[j, xb[:, j]] for j in range(d)], axis=1)  # (bs, d*E)
            h_pre = x_emb @ W1 + b1
            h = np.maximum(h_pre, 0)
            logits = h @ W2 + b2

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            grad_logits = (probs / bs).astype(np.float32)

            # Backprop
            grad_W2 = h.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_h = grad_logits @ W2.T
            grad_h_pre = grad_h * (h_pre > 0)
            grad_W1 = x_emb.T @ grad_h_pre + L2 * W1
            grad_b1 = grad_h_pre.sum(axis=0)

            # Gradient for embeddings
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                sl = W1_slices[j]
                grad_emb_j = grad_h_pre @ W1[sl[0]:sl[1], :].T  # (bs, E)
                # Scatter add
                np.add.at(grad_emb[j], xb[:, j], grad_emb_j)

            grads = [grad_emb, grad_W1, grad_b1, grad_W2, grad_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    return params

def evaluate(X, y, d, C, params):
    emb, W1, b1, W2, b2 = params
    n = X.shape[0]
    correct = 0
    for s in range(0, n, 1024):
        xb, yb = X[s:s+1024], y[s:s+1024]
        bs = len(yb)
        x_emb = np.concatenate([emb[j, xb[:, j]] for j in range(d)], axis=1)
        h = np.maximum(x_emb @ W1 + b1, 0)
        logits = h @ W2 + b2
        pred = logits.argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]

    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y_all)

    # Split: last 20% for tuning
    tune_size = n // 5
    train_size = n - tune_size
    X_train, y_train = X_all[:train_size], y_all[:train_size]
    X_tune, y_tune = X_all[train_size:], y_all[train_size:]

    best_acc = -1.0
    best_params = None
    best_config = None

    for E, H in GRID:
        rng = np.random.default_rng(SEED)
        # Train on train split for fewer epochs for tuning
        params = train_model(X_train, y_train, d, C, E, H, rng, SAMPLES // 5, MAX_EPOCHS // 5)
        acc = evaluate(X_tune, y_tune, d, C, params)
        print(f"Config E={E} H={H}: tune acc={acc:.4f}", file=sys.stderr)
        if acc > best_acc:
            best_acc = acc
            best_params = params
            best_config = (E, H)

    print(f"Best config: E={best_config[0]} H={best_config[1]} acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best config
    rng = np.random.default_rng(SEED)
    E, H = best_config
    emb, W1, b1, W2, b2 = train_model(X_all, y_all, d, C, E, H, rng, SAMPLES, MAX_EPOCHS)

    # Precompute T table: d x 256 x H
    T = np.zeros((d, 256, H), dtype=np.float32)
    for j in range(d):
        sl = slice(j * E, (j + 1) * E)
        W1_slice = W1[sl, :]
        T[j] = emb[j] @ W1_slice  # (256, E) @ (E, H) -> (256, H)

    # Write weights.bin
    header = struct.pack("<5i", MAGIC, d, E, H, C)
    out = bytearray()
    out += header
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 20 || hd[0] != 0x454D4231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 5);
    const float *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H);
    float *sc = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(acc, b1, H * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) acc[h] += t[h];
        }
        for (int h = 0; h < H; h++) if (acc[h] < 0.0f) acc[h] = 0.0f;
        for (int c = 0; c < C; c++) sc[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float ah = acc[h];
            const float *w = W2 + (long)h * C;
            for (int c = 0; c < C; c++) sc[c] += ah * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```