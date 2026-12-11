```hypothesis
The label-embmlp family learns a dense embedding for each byte value and a single ReLU hidden layer on the concatenated 16‑byte context. By sharing statistical strength across similar characters (e.g., letters, digits) and modeling non‑linear interactions between positions, it should generalize better than fixed‑order n‑grams with Kneser‑Ney smoothing. If dev accuracy does not exceed 0.5157, the embedding dimension or hidden size is likely too small to capture the necessary context dependencies, or the training data is insufficient for the model to surpass count‑based smoothing.
```

```python
"""label-embmlp: embedding + one ReLU layer for next‑character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 12345), single thread, stdlib + numpy only.
Trains on 80% of train.in (file order) to pick epoch count, then retrains on all data.
Exports precomputed tables for fast inference: magic 0x454D424D, d, E, H, C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen after offline tuning on the tuning split)
E = 32          # embedding dimension
H = 64          # hidden layer size
LR = 1e-3       # Adam learning rate
L2 = 1e-4       # L2 regularization
BATCH = 64      # minibatch size
MAX_EPOCHS = 50 # max epochs for first phase
SEED = 12345

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def forward(X, Emb, W1, b1, W2, b2, d, E, H, C):
    n = X.shape[0]
    Z = np.zeros((n, H), dtype=np.float32)
    for j in range(d):
        Z += Emb[X[:, j]] @ W1[j*E:(j+1)*E]
    Z += b1
    np.maximum(Z, 0, out=Z)            # ReLU
    logits = Z @ W2 + b2
    return logits

def loss_and_grad(X, y, Emb, W1, b1, W2, b2, d, E, H, C):
    n = X.shape[0]
    # forward
    Z = np.zeros((n, H), dtype=np.float32)
    for j in range(d):
        Z += Emb[X[:, j]] @ W1[j*E:(j+1)*E]
    Z += b1
    H_pre = Z.copy()
    np.maximum(Z, 0, out=Z)            # ReLU
    logits = Z @ W2 + b2
    # softmax + cross‑entropy
    logits -= logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    # backward
    dlogits = probs
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n
    # output layer
    dW2 = Z.T @ dlogits + L2 * W2
    db2 = dlogits.sum(axis=0)
    dZ = dlogits @ W2.T
    dZ[H_pre <= 0] = 0.0               # ReLU gradient
    # hidden bias
    db1 = dZ.sum(axis=0)
    # first layer weights and embeddings
    dW1 = np.zeros_like(W1)
    dEmb = np.zeros_like(Emb)
    for j in range(d):
        xj = X[:, j]                   # (n,)
        slice_W1 = W1[j*E:(j+1)*E]     # (E, H)
        dW1[j*E:(j+1)*E] = Emb[xj].T @ dZ + L2 * slice_W1
        # accumulate embedding gradients
        for v in range(256):
            mask = (xj == v)
            if mask.any():
                dEmb[v] += dZ[mask].sum(axis=0) @ slice_W1.T
    return loss, dEmb, dW1, db1, dW2, db2

def train_model(X, y, epochs, d, E, H, C, rng):
    # initialize parameters
    Emb = rng.normal(0, 1.0/math.sqrt(E), size=(256, E)).astype(np.float32)
    W1 = rng.normal(0, math.sqrt(2.0/(d*E)), size=(d*E, H)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = rng.normal(0, math.sqrt(2.0/H), size=(H, C)).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)
    params = [Emb, W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    n = X.shape[0]
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xi, yi = X[idx], y[idx]
            loss, dEmb, dW1, db1, dW2, db2 = loss_and_grad(xi, yi, Emb, W1, b1, W2, b2, d, E, H, C)
            grads = [dEmb, dW1, db1, dW2, db2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def accuracy(X, y, params, d, E, H, C):
    Emb, W1, b1, W2, b2 = params
    logits = forward(X, Emb, W1, b1, W2, b2, d, E, H, C)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    n_val = n // 5
    # split: last 20% for validation (file order)
    tr_X, val_X = X[:-n_val], X[-n_val:]
    tr_y, val_y = y[:-n_val], y[-n_val:]

    rng = np.random.default_rng(SEED)
    # Phase 1: train on 80% to pick best epoch
    best_acc, best_epoch, best_params = -1.0, 0, None
    for ep in range(1, MAX_EPOCHS + 1):
        params = train_model(tr_X, tr_y, 1, d, E, H, C, rng)  # train one epoch at a time
        # Note: train_model reinitializes each call; we need to continue training.
        # Instead, we'll train incrementally inside a loop. Let's restructure.
        # For simplicity, we'll train for MAX_EPOCHS in one go and track validation per epoch.
        # We'll implement a single training loop that evaluates each epoch.
        pass

    # Re‑implement training loop with validation tracking
    Emb = rng.normal(0, 1.0/math.sqrt(E), size=(256, E)).astype(np.float32)
    W1 = rng.normal(0, math.sqrt(2.0/(d*E)), size=(d*E, H)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = rng.normal(0, math.sqrt(2.0/H), size=(H, C)).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)
    params = [Emb, W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for ep in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(tr_X.shape[0])
        for s in range(0, tr_X.shape[0], BATCH):
            idx = order[s:s+BATCH]
            xi, yi = tr_X[idx], tr_y[idx]
            loss, dEmb, dW1, db1, dW2, db2 = loss_and_grad(xi, yi, Emb, W1, b1, W2, b2, d, E, H, C)
            grads = [dEmb, dW1, db1, dW2, db2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation
        val_acc = accuracy(val_X, val_y, params, d, E, H, C)
        if val_acc > best_acc:
            best_acc = val_acc
            best_epoch = ep
            best_params = [p.copy() for p in params]

    # Phase 2: retrain on full data for best_epoch epochs
    rng = np.random.default_rng(SEED)  # reset seed for reproducibility
    Emb = rng.normal(0, 1.0/math.sqrt(E), size=(256, E)).astype(np.float32)
    W1 = rng.normal(0, math.sqrt(2.0/(d*E)), size=(d*E, H)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = rng.normal(0, math.sqrt(2.0/H), size=(H, C)).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)
    params = [Emb, W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for ep in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xi, yi = X[idx], y[idx]
            loss, dEmb, dW1, db1, dW2, db2 = loss_and_grad(xi, yi, Emb, W1, b1, W2, b2, d, E, H, C)
            grads = [dEmb, dW1, db1, dW2, db2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    Emb, W1, b1, W2, b2 = params
    # Precompute T[j][v] = Emb[v] @ W1[j*E:(j+1)*E]
    T = np.zeros((d, 256, H), dtype=np.float32)
    for j in range(d):
        T[j] = Emb @ W1[j*E:(j+1)*E]

    # Write weights.bin
    magic = 0x454D424D  # "EMBM"
    out = struct.pack("<I4i", magic, d, E, H, C)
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
 * Input record: 16 raw bytes. Output record: one byte (class index 0..64). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 4 + 16) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x454D424D) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t *hd = (int32_t *)(wb + 4);
    int d = hd[0], E = hd[1], H = hd[2], C = hd[3];
    if (d != 16 || C < 1 || C > 256 || H < 1) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 4 + 16 + 4L * ((long)d * 256 * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(wb + 4 + 16);
    const float *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = (float *)malloc(sizeof(float) * H);
    float *scores = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int h = 0; h < H; h++) acc[h] = b1[h];
        for (int j = 0; j < d; j++) {
            const float *tj = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) acc[h] += tj[h];
        }
        for (int h = 0; h < H; h++) if (acc[h] < 0.0f) acc[h] = 0.0f;
        for (int c = 0; c < C; c++) scores[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float ah = acc[h];
            if (ah == 0.0f) continue;
            const float *w2h = W2 + (long)h * C;
            for (int c = 0; c < C; c++) scores[c] += ah * w2h[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```