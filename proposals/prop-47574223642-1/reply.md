```hypothesis
Family: label-embmlp (positional embeddings + one ReLU layer).  
Why: Character-level language modeling benefits from dense representations of each context position; a small embedding table per position (16×256×E) followed by a hidden layer captures n-gram interactions more parameter-efficiently than one-hot linear models and generalizes better than fixed-order Kneser-Ney on this 24k-token dataset.  
Failure signal: dev accuracy ≤ 0.5157 (label-kn) or inference cost ≥ label-kn's Ir/item.
```

```python
"""label-embmlp: positional embeddings + one ReLU layer for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Grid-searches (E,H,lr) on last 20% of train.in, then retrains on all data.
Exports: magic 0x454D424D, d, V, E, H, C; float32 emb[d][V][E], W1[d*E][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
VAL_FRAC = 0.2
GRID = [
    (8, 64, 3e-3),
    (8, 128, 3e-3),
    (16, 64, 1e-3),
    (16, 128, 1e-3),
]
EPOCHS_SEARCH = 5
EPOCHS_FULL = 20
BATCH = 256
L2 = 1e-5
PATIENCE = 3


def read_recs(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def accuracy(logits, y):
    return np.mean(np.argmax(logits, axis=1) == y)


def forward(emb, W1, b1, W2, b2, X_idx):
    # X_idx: (N, d) int32
    N, d = X_idx.shape
    E = emb.shape[2]
    H = W1.shape[1]
    # gather embeddings
    x = emb[np.arange(d)[None, :], X_idx].reshape(N, d * E)  # (N, d*E)
    h = x @ W1 + b1
    np.maximum(h, 0, out=h)
    logits = h @ W2 + b2
    return logits, h, x


def backward(x, h, W2, y, logits, N):
    # grad_logits = softmax - onehot
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    probs /= N
    # grad_W2 = h.T @ probs
    grad_W2 = h.T @ probs
    grad_b2 = probs.sum(axis=0)
    # grad_h = probs @ W2.T
    grad_h = probs @ W2.T
    grad_h[h <= 0] = 0.0
    grad_W1 = x.T @ grad_h
    grad_b1 = grad_h.sum(axis=0)
    return grad_W1, grad_b1, grad_W2, grad_b2


def train_loop(X_idx, y, emb, W1, b1, W2, b2, lr, epochs, rng, X_val=None, y_val=None):
    N, d = X_idx.shape
    E = emb.shape[2]
    H = W1.shape[1]
    C = W2.shape[1]
    # Adam state
    params = [emb, W1, b1, W2, b2]
    shapes = [p.shape for p in params]
    ms = [np.zeros(s, np.float32) for s in shapes]
    vs = [np.zeros(s, np.float32) for s in shapes]
    t = 0
    best_val = -1.0
    best_params = None
    wait = 0
    for ep in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            xb = X_idx[idx]
            yb = y[idx]
            logits, h, x = forward(emb, W1, b1, W2, b2, xb)
            grads = backward(x, h, W2, yb, logits, len(yb))
            # add L2
            grads[0] += L2 * W1
            grads[2] += L2 * W2
            # emb has no L2 (could add but skip)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = ms[i], vs[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        if X_val is not None:
            val_logits = forward(emb, W1, b1, W2, b2, X_val)[0]
            val_acc = accuracy(val_logits, y_val)
            if val_acc > best_val:
                best_val = val_acc
                best_params = [p.copy() for p in params]
                wait = 0
            else:
                wait += 1
                if wait >= PATIENCE:
                    break
    if best_params is not None:
        for i, p in enumerate(params):
            p[:] = best_params[i]
    return params


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    V = 256
    C = card["classes"]
    # load data
    X_recs = read_recs(sys.argv[2])
    y_recs = read_recs(sys.argv[3])
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in y_recs], dtype=np.int64)
    n = len(y)
    assert n == len(X)
    # split
    val_size = int(n * VAL_FRAC)
    train_size = n - val_size
    X_train, X_val = X[:train_size], X[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]
    rng = np.random.default_rng(SEED)
    # grid search
    best_score = -1.0
    best_hp = None
    best_weights = None
    for E, H, lr in GRID:
        # init
        emb = (rng.uniform(-1, 1, (d, V, E)) * math.sqrt(6.0 / (V * E))).astype(np.float32)
        W1 = (rng.uniform(-1, 1, (d * E, H)) * math.sqrt(6.0 / (d * E))).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        train_loop(X_train, y_train, emb, W1, b1, W2, b2, lr, EPOCHS_SEARCH, rng, X_val, y_val)
        val_logits = forward(emb, W1, b1, W2, b2, X_val)[0]
        val_acc = accuracy(val_logits, y_val)
        if val_acc > best_score:
            best_score = val_acc
            best_hp = (E, H, lr)
            best_weights = [emb.copy(), W1.copy(), b1.copy(), W2.copy(), b2.copy()]
    # retrain on full data
    E, H, lr = best_hp
    emb, W1, b1, W2, b2 = best_weights
    train_loop(X, y, emb, W1, b1, W2, b2, lr, EPOCHS_FULL, rng)
    # write weights
    magic = 0x454D424D  # 'EMBM'
    header = struct.pack("<5i", magic, d, V, E, H, C)
    # order: emb[d][V][E], W1[d*E][H], b1[H], W2[H][C], b2[C]
    out = header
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
/* label-embmlp inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=16). Output record: 1 byte class index.
 * Weights format: magic 0x454D424D, int32 d, V, E, H, C; float32 emb[d][V][E], W1[d*E][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 24 || hd[0] != 0x454D424D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], V = hd[2], E = hd[3], H = hd[4], C = hd[5];
    if (d != 16 || V != 256 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 24 +
        (size_t)d * V * E * sizeof(float) +
        (size_t)d * E * H * sizeof(float) +
        (size_t)H * sizeof(float) +
        (size_t)H * C * sizeof(float) +
        (size_t)C * sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }
    const float *emb = (const float *)(hd + 6);
    const float *W1 = emb + (size_t)d * V * E;
    const float *b1 = W1 + (size_t)d * E * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (size_t)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_emb = malloc(sizeof(float) * d * E);
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // gather embeddings
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((size_t)j * V + xi[j]) * E;
            memcpy(x_emb + j * E, e, E * sizeof(float));
        }
        // hidden layer: h = ReLU(x_emb @ W1 + b1)
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int v = 0; v < d * E; v++) sum += x_emb[v] * W1[(size_t)v * H + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < H; u++) sum += h[u] * W2[(size_t)u * C + c];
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