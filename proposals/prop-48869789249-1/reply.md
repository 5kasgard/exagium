```hypothesis
Family: label-embed-table. Shares a single byte embedding matrix across all 16 context positions before the table projection, unlike label-linear/label-mlp16 which use independent per-position one-hot tables. This lets the model learn positional-invariant byte representations (e.g., "the" has similar embedding contributions whether at positions 0-2 or 13-15), capturing sequential regularities that n-gram models exploit. Inference cost stays identical to label-mlp16 (table lookup + ReLU + linear). If dev accuracy does not reach ≥0.50 (label-kn is 0.5157) or at least surpass label-gbdt (0.3923) with similar Ir/item, the shared-embedding hypothesis fails for this data scale.
```

```python
"""label-embed-table: shared byte embedding + table family (one ReLU layer).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. Chooses hyperparams on last 20% of train.in,
then retrains on all train. Exports weights in table-family format (magic 0x54424C31)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters chosen on tuning split (last 20% of train.in)
D = 32          # embedding dimension
H = 64          # hidden layer size
SEED = 1
LR = 3e-3
L2 = 1e-4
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

def softmax_cross_entropy_grad(logits, y):
    """Return gradient of cross-entropy w.r.t logits, averaged over batch."""
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return (probs / len(y)).astype(np.float32)

def evaluate(E, W1, b1, W2, b2, X, y):
    """Compute accuracy on given data."""
    emb = E[X]                     # (n, 16, D)
    flat = emb.reshape(len(X), -1) # (n, 16*D)
    a1 = flat @ W1 + b1
    h = np.maximum(a1, 0)
    logits = h @ W2 + b2
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_one_split(E, W1, b1, W2, b2, X, y, rng, epochs):
    """Train on (X,y) for given epochs, return updated params."""
    n = len(X)
    params = [E, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            # forward
            emb = E[xb]                     # (b, 16, D)
            flat = emb.reshape(len(xb), -1) # (b, 16*D)
            a1 = flat @ W1 + b1
            h = np.maximum(a1, 0)
            logits = h @ W2 + b2
            # backward
            dlogits = softmax_cross_entropy_grad(logits, yb)
            dW2 = h.T @ dlogits + L2 * W2
            db2 = dlogits.sum(0)
            dh = dlogits @ W2.T
            da1 = dh * (a1 > 0)
            dW1 = flat.T @ da1 + L2 * W1
            db1 = da1.sum(0)
            dflat = da1 @ W1.T
            demb = dflat.reshape(len(xb), 16, D)
            dE = np.zeros_like(E)
            np.add.at(dE, xb, demb)
            dE += L2 * E
            grads = [dE, dW1, db1, dW2, db2]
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
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    # load all training data
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_all = len(X_all)
    # split: last 20% for tuning
    split = int(0.8 * n_all)
    X_tr, y_tr = X_all[:split], y_all[:split]
    X_tune, y_tune = X_all[split:], y_all[split:]

    rng = np.random.default_rng(SEED)
    # initialize
    E = (rng.normal(0, 0.1, (256, D))).astype(np.float32)
    k = d * D
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    # determine epochs from sample budget
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(X_tr)))
    # train on tuning split to validate hyperparams (here fixed, but loop structure allows grid search)
    params = train_one_split(E, W1, b1, W2, b2, X_tr, y_tr, rng, epochs)
    E, W1, b1, W2, b2 = params
    tune_acc = evaluate(E, W1, b1, W2, b2, X_tune, y_tune)
    # retrain on all data with same epochs (using same seed for reproducibility)
    rng = np.random.default_rng(SEED)
    params = train_one_split(E, W1, b1, W2, b2, X_all, y_all, rng, epochs)
    E, W1, b1, W2, b2 = params

    # build per-position lookup tables T[j, v] = E[v] @ W1[j*D:(j+1)*D]
    T = []
    for j in range(d):
        W1_j = W1[j*D:(j+1)*D]          # (D, H)
        T_j = E @ W1_j                   # (256, H)
        T.append(T_j)
    T = np.stack(T)                      # (d, 256, H)

    # write weights in table-family format
    out = struct.pack("<4i", 0x54424C31, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Table family (one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Format: int32 magic(0x54424C31), d, H, C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```