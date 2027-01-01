```hypothesis
Propose label-posmlp: a positional MLP with per-position byte embeddings (E=8) concatenated and passed through one ReLU layer (H=64) to 65-class output. Unlike label-linear's bag-of-words sum, position-specific embeddings preserve local n-gram structure critical for character-level language modeling. Trained with Adam on the tuning split (last 20% of train.in) to select E,H, then on all data. Expected to beat label-kn (0.5157) by learning distributed positional patterns; if dev accuracy ≤0.5157 or inference cost exceeds label-linear, the hypothesis fails.
```

```python
"""label-posmlp: positional MLP with per-position embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Architecture: 16 positions, each with 256->E embedding. Concatenated (16*E) -> ReLU(H) -> Linear(65).
Hyperparameters (E,H) chosen on last 20% of train.in (tuning split), then trained on all train.
Exported as fused per-position tables: int32 magic 0x504F534D, d, H, C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
# Tuning grid: (embedding_size, hidden_size)
GRID = [(4, 32), (4, 64), (8, 32), (8, 64), (8, 128), (16, 64)]
TUNE_EPOCHS = 3  # epochs for hyperparameter selection on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def init_params(d, C, E, H, rng):
    # embeddings: list of d arrays (256, E)
    emb = [(rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32) for _ in range(d)]
    # W1: (d*E, H)
    W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # W2: (H, C)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    return emb, W1, b1, W2, b2


def forward(emb, W1, b1, W2, b2, X, E, H, C):
    n = X.shape[0]
    # concatenate embeddings
    cat = np.empty((n, 16 * E), np.float32)
    for j in range(16):
        cat[:, j * E:(j + 1) * E] = emb[j][X[:, j]]
    h = cat @ W1 + b1
    h = np.maximum(h, 0)
    logits = h @ W2 + b2
    return logits, h, cat


def backward(logits, h, cat, X, y, emb, W1, b1, W2, b2, E, H, C, L2):
    n = X.shape[0]
    # softmax gradient
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    probs /= n
    # output layer gradients
    gW2 = h.T @ probs + L2 * W2
    gb2 = probs.sum(0)
    # hidden gradient
    gh = probs @ W2.T
    gh[h <= 0] = 0.0
    # first layer gradients
    gW1 = cat.T @ gh + L2 * W1
    gb1 = gh.sum(0)
    # embedding gradients
    gemb = [np.zeros_like(e) for e in emb]
    for j in range(16):
        # slice of gW1 corresponding to position j
        w1_slice = gW1[j * E:(j + 1) * E, :]
        # accumulate gradient for each byte value
        np.add.at(gemb[j], X[:, j], gh @ w1_slice.T)
        # L2 on embeddings
        gemb[j] += L2 * emb[j]
    return gemb, gW1, gb1, gW2, gb2


def train_loop(X, y, emb, W1, b1, W2, b2, E, H, C, epochs, rng):
    n = X.shape[0]
    params = emb + [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xi, yi = X[idx], y[idx]
            logits, h, cat = forward(emb, W1, b1, W2, b2, Xi, E, H, C)
            grads = backward(logits, h, cat, Xi, yi, emb, W1, b1, W2, b2, E, H, C, L2)
            t += 1
            for p, gr in zip(params, grads):
                m, v = state[params.index(p)]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return emb, W1, b1, W2, b2


def accuracy(X, y, emb, W1, b1, W2, b2, E, H, C):
    logits, _, _ = forward(emb, W1, b1, W2, b2, X, E, H, C)
    pred = logits.argmax(1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_all.shape[1]
    assert d == 16

    n = len(X_all)
    split = int(0.8 * n)
    X_train, X_valid = X_all[:split], X_all[split:]
    y_train, y_valid = y_all[:split], y_all[split:]

    rng = np.random.default_rng(SEED)
    best_acc, best_cfg, best_params = -1, None, None

    for E, H in GRID:
        emb, W1, b1, W2, b2 = init_params(d, C, E, H, rng)
        emb, W1, b1, W2, b2 = train_loop(X_train, y_train, emb, W1, b1, W2, b2, E, H, C, TUNE_EPOCHS, rng)
        acc = accuracy(X_valid, y_valid, emb, W1, b1, W2, b2, E, H, C)
        if acc > best_acc:
            best_acc, best_cfg = acc, (E, H)
            best_params = (emb, W1, b1, W2, b2)

    E, H = best_cfg
    emb, W1, b1, W2, b2 = best_params
    # Retrain on full data
    rng_full = np.random.default_rng(SEED)
    emb, W1, b1, W2, b2 = init_params(d, C, E, H, rng_full)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    emb, W1, b1, W2, b2 = train_loop(X_all, y_all, emb, W1, b1, W2, b2, E, H, C, epochs, rng_full)

    # Fuse embeddings and W1 into per-position tables T[j][b] = emb[j][b] @ W1[j*E:(j+1)*E, :]
    T = np.empty((d, 256, H), np.float32)
    for j in range(d):
        T[j] = emb[j] @ W1[j * E:(j + 1) * E, :]

    # Write weights.bin
    # magic, d, H, C
    out = struct.pack("<4i", 0x504F534D, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-posmlp inference: ./infer weights.bin in.rec N
 * Input: 16-byte records. Output: 1-byte class index.
 * Weights format: int32 magic 0x504F534D, d, H, C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 16 || hd[0] != 0x504F534D) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad class count\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H);
    float *s = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int h = 0; h < H; h++) acc[h] = b1[h];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) acc[h] += t[h];
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float ah = acc[h] > 0.0f ? acc[h] : 0.0f;
            if (ah != 0.0f) {
                const float *w = W2 + (long)h * C;
                for (int c = 0; c < C; c++) s[c] += ah * w[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```