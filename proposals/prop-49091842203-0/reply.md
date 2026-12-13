```hypothesis
Family: label-smallmlp (tiny one-hidden-layer MLP with 8-32 ReLU units). The 8x8 optdigits pixels have local correlations that a linear model misses; a small MLP captures these with minimal overhead. Hyperparameters (hidden size, learning rate) are tuned on the last 20% of train.in. If dev accuracy does not exceed label-linear (0.9613) or inference cost exceeds 2x label-linear, the model is not worthwhile.
```

```python
"""label-smallmlp: tiny one-hidden-layer MLP for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encodes ordinal features as z-scored per byte (mean/std on training part).
Tunes H in {8,16,32}, lr in {1e-3,3e-3} on last 20% of train.in, then retrains on all.
Exports: magic 0x534D4C31, d, H, C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

# Hyperparameter grid
H_CHOICES = [8, 16, 32]
LR_CHOICES = [1e-3, 3e-3]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def normalize(X, mu, sd):
    return (X - mu) / sd


def train_eval(X_tr, y_tr, X_val, y_val, H, lr, rng):
    """Train on (X_tr, y_tr), return validation accuracy."""
    n_tr, d = X_tr.shape
    C = int(y_tr.max()) + 1
    # Initialize weights
    W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def sg(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))
    for _ in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X_tr[idx], y_tr[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = sg(logits, yy)
            # backward
            gh = g @ W2.T * (a > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Evaluate on validation
    a = X_val @ W1 + b1
    h = np.maximum(a, 0)
    logits = h @ W2 + b2
    preds = logits.argmax(axis=1)
    acc = (preds == y_val).mean()
    return acc, params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]

    # Split: last 20% for tuning
    n = len(X)
    split = int(0.8 * n)
    idx = np.arange(n)
    tr_idx, val_idx = idx[:split], idx[split:]

    X_tr_full, y_tr_full = X[tr_idx], y[tr_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    # Compute normalization on training part only
    mu = X_tr_full.mean(axis=0).astype(np.float64)
    sd = X_tr_full.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0

    X_tr_norm = normalize(X_tr_full.astype(np.float64), mu, sd).astype(np.float32)
    X_val_norm = normalize(X_val.astype(np.float64), mu, sd).astype(np.float32)

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_H = H_CHOICES[0]
    best_lr = LR_CHOICES[0]
    best_params = None

    for H in H_CHOICES:
        for lr in LR_CHOICES:
            # Use a fresh RNG for each config to keep deterministic across configs
            config_rng = np.random.default_rng(SEED + H * 1000 + int(lr * 1e6))
            acc, params = train_eval(X_tr_norm, y_tr_full, X_val_norm, y_val, H, lr, config_rng)
            if acc > best_acc:
                best_acc = acc
                best_H = H
                best_lr = lr
                best_params = params

    # Retrain on full data with best hyperparameters
    mu_full = X.mean(axis=0).astype(np.float64)
    sd_full = X.std(axis=0).astype(np.float64)
    sd_full[sd_full == 0] = 1.0
    X_full_norm = normalize(X.astype(np.float64), mu_full, sd_full).astype(np.float32)

    final_rng = np.random.default_rng(SEED + best_H * 1000 + int(best_lr * 1e6) + 12345)
    _, final_params = train_eval(X_full_norm, y, X_full_norm, y, best_H, best_lr, final_rng)
    W1, b1, W2, b2 = final_params

    # Build lookup tables T[j][v] = ((v - mu_j)/sd_j) * W1[j]
    T = np.zeros((d, 256, best_H), dtype=np.float32)
    for j in range(d):
        scale = (np.arange(256, dtype=np.float32) - mu_full[j]) / sd_full[j]
        T[j] = scale[:, None] * W1[j]  # (256, H)

    # Write weights
    magic = 0x534D4C31  # '1LMS'
    out = struct.pack("<4i", magic, d, best_H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-smallmlp inference: ./infer weights.bin in.rec N
 * Each input record: d bytes (pixels). Output: 1 byte class index.
 * Weights format: magic 0x534D4C31, int32 d, H, C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 16 || hd[0] != 0x534D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256 || H < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int h = 0; h < H; h++) acc[h] = b1[h];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) acc[h] += t[h];
        }
        // ReLU
        for (int h = 0; h < H; h++) if (acc[h] < 0.0f) acc[h] = 0.0f;
        // Output layer
        for (int c = 0; c < C; c++) scores[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float ah = acc[h];
            if (ah == 0.0f) continue;
            const float *w = W2 + (long)h * C;
            for (int c = 0; c < C; c++) scores[c] += ah * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```