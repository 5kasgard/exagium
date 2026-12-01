```hypothesis
Family: label-mlp256 — a two-layer MLP with 256 ReLU units on one-hot byte positions.
Why: The linear model (0.3375) cannot capture interactions between the 16 context bytes. A hidden layer of 256 units adds capacity for such interactions while staying small enough for fast inference. Early stopping on the tuning split (last 20% of train) prevents overfitting.
Failure signal: Dev accuracy ≤ 0.34 or inference cost > 2× label-linear.
```

```python
"""Two-layer MLP with 256 ReLU units for next-char prediction (tinyshakespeare).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, uses only stdlib + numpy.
Trains on 80% of train.in, validates on last 20% (tuning split) with early stopping,
then retrains on all data for the best epoch count.
Exports weights in the same format as label-linear (magic 0x54424C31)."""
import json, math, struct, sys

import numpy as np

H = 256
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 200
PATIENCE = 10
LR_DECAY_EPOCHS = 50
LR_DECAY_FACTOR = 0.5


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_cross_entropy_grad(logits, y):
    """Return gradient of cross-entropy w.r.t. logits, shape (batch, C)."""
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)


def forward(z, W1, b1, W2, b2):
    a = z @ W1 + b1
    h = np.maximum(a, 0)
    logits = h @ W2 + b2
    return a, h, logits


def evaluate(Z, y, W1, b1, W2, b2):
    _, _, logits = forward(Z, W1, b1, W2, b2)
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    preds = probs.argmax(axis=1)
    acc = (preds == y).mean()
    return loss, acc


def train_loop(Z_tr, y_tr, Z_val, y_val, W1, b1, W2, b2, rng, lr, epochs):
    n = Z_tr.shape[0]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in (W1, b1, W2, b2)]
    t = 0
    best_val_loss = float('inf')
    best_epoch = 0
    best_params = None
    wait = 0

    for epoch in range(1, epochs + 1):
        if epoch > 1 and epoch % LR_DECAY_EPOCHS == 0:
            lr *= LR_DECAY_FACTOR

        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_tr[idx], y_tr[idx]
            a, h, logits = forward(z, W1, b1, W2, b2)
            g = softmax_cross_entropy_grad(logits, yy)          # (B, C)
            gh = g @ W2.T * (a > 0)                            # (B, H)

            grads = [
                z.T @ gh + L2 * W1,                            # W1
                gh.sum(0),                                     # b1
                h.T @ g + L2 * W2,                             # W2
                g.sum(0),                                      # b2
            ]
            t += 1
            for i, (p, gr) in enumerate(zip([W1, b1, W2, b2], grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

        val_loss, _ = evaluate(Z_val, y_val, W1, b1, W2, b2)
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            best_epoch = epoch
            best_params = [W1.copy(), b1.copy(), W2.copy(), b2.copy()]
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    return best_epoch, best_params


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]

    # Build one-hot encoding matrices from the full training set (as label-linear does)
    enc = []
    for j, t in enumerate(card["input"]["types"]):
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)

    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n, k = Z.shape

    # Split: last 20% for validation (tuning split)
    split = int(n * 0.8)
    Z_tr, Z_val = Z[:split], Z[split:]
    y_tr, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    # Initialize parameters
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    # Train on 80% with early stopping
    best_epoch, best_params = train_loop(Z_tr, y_tr, Z_val, y_val, W1, b1, W2, b2, rng, LR, MAX_EPOCHS)

    # Retrain on all data for best_epoch epochs
    W1, b1, W2, b2 = [
        (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32),
        np.zeros(H, np.float32),
        (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32),
        np.zeros(C, np.float32),
    ]
    # Reset Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in (W1, b1, W2, b2)]
    t = 0
    lr = LR
    for epoch in range(1, best_epoch + 1):
        if epoch > 1 and epoch % LR_DECAY_EPOCHS == 0:
            lr *= LR_DECAY_FACTOR
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a, h, logits = forward(z, W1, b1, W2, b2)
            g = softmax_cross_entropy_grad(logits, yy)
            gh = g @ W2.T * (a > 0)

            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g + L2 * W2,
                g.sum(0),
            ]
            t += 1
            for i, (p, gr) in enumerate(zip([W1, b1, W2, b2], grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights in label-linear format
    off, T = 0, []
    for E in enc:
        T.append((E.astype(np.float32) @ W1[off:off + E.shape[1]]).astype(np.float32))
        off += E.shape[1]
    out = struct.pack("<4i", 0x54424C31, d, H, C) + np.stack(T).astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Table family (linear, or one ReLU layer) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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