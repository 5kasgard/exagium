```hypothesis
label-mlptiny: a tiny one-hidden-layer MLP with ReLU, trained with Adam, using per-feature z-score normalization and precomputed first-layer lookup tables for fast inference. Hidden size (4,8,16,32) is tuned on the last 20% of training data. Expected to beat label-linear (0.9613) with similar low inference cost (O(d*H + H*C)). If dev accuracy ≤ 0.9613 or inference cost > 2× label-linear, the hypothesis fails.
```

```python
"""label-mlptiny: tiny MLP with one hidden ReLU layer, per-feature z-score, precomputed lookup tables.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
H_CHOICES = [4, 8, 16, 32]  # hidden sizes to try on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def preprocess(card, X):
    """Return (encoders, d) where encoders[j] is (256, feat_dim) for feature j."""
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])  # (256,1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals))); E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
    return enc


def train_mlp(Z, y, H, C, rng):
    """Train MLP on given data, return (W1, b1, W2, b2)."""
    n, k = Z.shape
    # Xavier init
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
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
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def evaluate(Z, y, params):
    W1, b1, W2, b2 = params
    a = Z @ W1 + b1
    h = np.maximum(a, 0)
    logits = h @ W2 + b2
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(X)
    split = int(0.8 * n)
    # tuning split is last 20% in file order
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    # preprocess on full training set (for final model) but we need encoders for each split separately?
    # The contract says choose settings on tuning split, then train on all of train.
    # So we should preprocess using statistics from the training split (first 80%) when tuning,
    # and from full train when final training.
    # However, the example uses the whole train.in for preprocessing. But to avoid data leakage,
    # we should compute normalization on the training split only during tuning.
    # We'll follow the contract: choose settings on tuning split (last 20%), then train on all.
    # So during tuning, we preprocess using X_train statistics, apply to X_val.
    # For final model, we preprocess using all X.

    rng = np.random.default_rng(SEED)

    # Hyperparameter search
    best_H, best_acc = H_CHOICES[0], -1.0
    for H in H_CHOICES:
        # preprocess on training split
        enc_train = preprocess(card, X_train)
        Z_train = np.concatenate([E[X_train[:, j]] for j, E in enumerate(enc_train)], axis=1).astype(np.float32)
        # apply same encoders to validation
        Z_val = np.concatenate([E[X_val[:, j]] for j, E in enumerate(enc_train)], axis=1).astype(np.float32)

        params = train_mlp(Z_train, y_train, H, C, rng)
        acc = evaluate(Z_val, y_val, params)
        if acc > best_acc:
            best_acc, best_H = acc, H

    # Final training on all data with best_H
    enc_full = preprocess(card, X)
    Z_full = np.concatenate([E[X[:, j]] for j, E in enumerate(enc_full)], axis=1).astype(np.float32)
    params = train_mlp(Z_full, y, best_H, C, rng)
    W1, b1, W2, b2 = params

    # Build lookup tables T: for each feature j, for each byte value 0..255, vector of size H
    # T[j][v] = enc_full[j][v] @ W1  (since enc_full[j] is (256,1) for ordinal)
    d = X.shape[1]
    T = np.zeros((d, 256, best_H), dtype=np.float32)
    for j, E in enumerate(enc_full):
        # E is (256, feat_dim), W1 slice for this feature
        feat_dim = E.shape[1]
        # We need to know which columns of W1 correspond to this feature.
        # Since we concatenated in order, we can track offset.
        pass  # We'll compute offset in loop below

    # Actually, we need to know the offset of each feature in the concatenated Z.
    # Let's recompute with offset tracking.
    off = 0
    for j, E in enumerate(enc_full):
        feat_dim = E.shape[1]
        # W1[off:off+feat_dim] is (feat_dim, H)
        # E @ W1[off:off+feat_dim] -> (256, H)
        T[j] = (E.astype(np.float32) @ W1[off:off+feat_dim]).astype(np.float32)
        off += feat_dim

    # Write weights.bin
    # Magic: 0x4D4C5031 ("MLP1")
    # int32: d, H, C
    # float32: T[d][256][H] (row-major: d, then 256, then H)
    # float32: b1[H]
    # float32: W2[H][C] (row-major)
    # float32: b2[C]
    magic = 0x4D4C5031
    header = struct.pack("<4i", magic, d, best_H, C)
    out = header
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-mlptiny inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d from weights). Output: one byte class index.
 * Weights format: magic 0x4D4C5031, int32 d, H, C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 16 || hd[0] != 0x4D4C5031) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256 || H < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L
        + 4L * d * 256 * H
        + 4L * H
        + 4L * H * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc1 = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // acc1 = b1
        memcpy(acc1, b1, sizeof(float) * H);

        // accumulate first layer: for each feature j, add T[j][xi[j]]
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) acc1[h] += t[h];
        }

        // ReLU
        for (int h = 0; h < H; h++) if (acc1[h] < 0.0f) acc1[h] = 0.0f;

        // output layer: scores = b2 + acc1 @ W2
        memcpy(scores, b2, sizeof(float) * C);
        for (int h = 0; h < H; h++) {
            float ah = acc1[h];
            if (ah == 0.0f) continue;
            const float *w2h = W2 + (long)h * C;
            for (int c = 0; c < C; c++) scores[c] += ah * w2h[c];
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```