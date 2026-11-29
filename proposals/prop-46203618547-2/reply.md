```hypothesis
Family: label-embmlp (embedding + one-hidden-layer MLP with per-position byte lookup).
Why: The linear model (label-linear) uses 16*256*65 parameters but cannot capture cross-position interactions. A small MLP with a shared hidden layer (H=64) adds non-linearity and interaction modeling with similar parameter count (~266k). The per-position lookup table (16*256*H) feeds into a ReLU layer then a 65-class output. Hyperparameter H is chosen on the tuning split (last 20% of train) from {32,64,128} then retrained on all data. This should beat label-linear's 0.3375 accuracy while keeping inference fast (few thousand instructions/item).
Failure: If validation accuracy does not exceed label-linear for any H, or if inference cost exceeds label-gbdt.
```

```python
"""label-embmlp: per-position byte embeddings summed into a hidden ReLU layer, then linear to 65 classes.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, numpy only. Chooses hidden size H on tuning split (last 20% of train)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
H_CANDIDATES = [32, 64, 128]  # tried on tuning split


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(params, X, y, d, H, C):
    T, b1, W2, b2 = params
    n = X.shape[0]
    correct = 0
    for s in range(0, n, 1024):
        xb = X[s:s+1024]
        yb = y[s:s+1024]
        acc = np.tile(b1, (xb.shape[0], 1))
        for j in range(d):
            acc += T[j*256 + xb[:, j]]
        np.maximum(acc, 0, out=acc)
        scores = acc @ W2 + b2
        pred = scores.argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / n


def train_model(X, y, d, H, C, epochs, rng):
    fan_in = d * 256
    T = (rng.uniform(-1, 1, (fan_in, H)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [T, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = X.shape[0]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            # forward
            acc = np.tile(b1, (len(idx), 1))
            for j in range(d):
                acc += T[j*256 + xb[:, j]]
            h = np.maximum(acc, 0)
            scores = h @ W2 + b2
            # softmax cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            dscores = probs / len(yb)
            # backward
            dW2 = h.T @ dscores + L2 * W2
            db2 = dscores.sum(axis=0)
            dh = dscores @ W2.T
            dh[acc <= 0] = 0.0
            dT = np.zeros_like(T)
            for j in range(d):
                np.add.at(dT, j*256 + xb[:, j], dh)
            dT += L2 * T
            db1 = dh.sum(axis=0)
            grads = [dT, db1, dW2, db2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    val_size = n // 5
    train_X, val_X = X[:-val_size], X[-val_size:]
    train_y, val_y = y[:-val_size], y[-val_size:]

    rng = np.random.default_rng(SEED)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / max(1, len(train_X))))

    best_H, best_acc = H_CANDIDATES[0], -1.0
    for H in H_CANDIDATES:
        params = train_model(train_X, train_y, d, H, C, epochs, rng)
        acc = accuracy(params, val_X, val_y, d, H, C)
        if acc > best_acc:
            best_acc, best_H = acc, H

    # retrain on full data with best_H
    epochs_full = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    params = train_model(X, y, d, best_H, C, epochs_full, rng)
    T, b1, W2, b2 = params

    # write weights: magic, d, H, C; then T (d*256*H), b1 (H), W2 (H*C), b2 (C)
    magic = 0x4D4C5031  # "MLP1"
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
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64).
 * Weights format: magic(0x4D4C5031), d, H, C (int32); T[d*256*H] (float32); b1[H]; W2[H*C]; b2[C]. */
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
    if (d != 16 || C != 65 || H < 1 || H > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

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
        memcpy(acc, b1, H * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) acc[h] += t[h];
        }
        for (int h = 0; h < H; h++) if (acc[h] < 0.0f) acc[h] = 0.0f;
        memcpy(scores, b2, C * sizeof(float));
        for (int h = 0; h < H; h++) {
            float ah = acc[h];
            if (ah != 0.0f) {
                const float *w = W2 + (long)h * C;
                for (int c = 0; c < C; c++) scores[c] += ah * w[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(acc); free(scores);
    return 0;
}
```