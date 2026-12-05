```hypothesis
Family: label-rnn (simple recurrent network with tanh hidden units and learned character embeddings).
Why: RNNs naturally model variable-length sequential dependencies within the 16-byte context and share statistical strength across characters via embeddings, which should surpass fixed-order n-gram smoothing (Kneser-Ney) on this character-level task.
Failure: Dev accuracy ≤ 0.5157 (Kneser-Ney) or CPU cost per item >2× label-kn.
```

```python
"""label-rnn: simple recurrent network for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, numpy only.
Architecture: embedding (65 x H) -> tanh RNN (H x H) -> linear (H x 65).
Hyperparameters chosen on last 20% of train.in (validation), then retrained on all data.
Exported weights: magic 0x524E4E01, d, H, C; float32 E[C][H], W_hh[H][H], b_h[H], W_hy[H][C], b_y[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
BATCH = 64
MAX_EPOCHS = 20
L2 = 1e-4
HIDDEN_SIZES = [32, 64, 128]
LEARNING_RATES = [1e-3, 3e-3]
VAL_FRACTION = 0.2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax(x):
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x, dtype=np.float32)
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy_loss(logits, y):
    probs = softmax(logits)
    return -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()


def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()


def init_params(H, C, rng):
    # Embedding
    E = rng.uniform(-0.1, 0.1, (C, H)).astype(np.float32)
    # RNN
    W_hh = rng.uniform(-0.1, 0.1, (H, H)).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    # Output
    W_hy = rng.uniform(-0.1, 0.1, (H, C)).astype(np.float32)
    b_y = np.zeros(C, np.float32)
    return E, W_hh, b_h, W_hy, b_y


def forward_batch(X_batch, E, W_hh, b_h, W_hy, b_y):
    """X_batch: (B, 16) uint8. Returns (logits, hs) where hs: (B, 16, H)."""
    B = X_batch.shape[0]
    H = W_hh.shape[0]
    hs = np.zeros((B, 16, H), dtype=np.float32)
    h = np.zeros((B, H), dtype=np.float32)
    for t in range(16):
        h = np.tanh(E[X_batch[:, t]] + h @ W_hh.T + b_h, dtype=np.float32)
        hs[:, t] = h
    logits = hs[:, -1] @ W_hy.T + b_y
    return logits, hs


def backward_batch(X_batch, y_batch, hs, E, W_hh, b_h, W_hy, b_y):
    """Compute gradients for a batch. Returns (dE, dW_hh, db_h, dW_hy, db_y)."""
    B = X_batch.shape[0]
    H = W_hh.shape[0]
    C = W_hy.shape[1]

    logits = hs[:, -1] @ W_hy.T + b_y
    probs = softmax(logits)
    dlogits = probs
    dlogits[np.arange(B), y_batch] -= 1
    dlogits /= B

    dW_hy = dlogits.T @ hs[:, -1]          # (C, H)
    db_y = dlogits.sum(axis=0)             # (C,)

    dh_next = dlogits @ W_hy               # (B, H)

    dE = np.zeros_like(E)
    dW_hh = np.zeros_like(W_hh)
    db_h = np.zeros_like(b_h)

    for t in reversed(range(16)):
        h_t = hs[:, t]
        dtanh = 1.0 - h_t * h_t
        da = dh_next * dtanh               # (B, H)

        # gradients for this step
        np.add.at(dE, X_batch[:, t], da)
        db_h += da.sum(axis=0)
        if t > 0:
            dW_hh += da.T @ hs[:, t - 1]
            dh_next = da @ W_hh
        else:
            dh_next = da @ W_hh  # h_{-1} is zero, no further backprop

    return dE, dW_hh, db_h, dW_hy, db_y


def train_split(X, y, H, lr, rng):
    """Train on given split, return params and Adam state."""
    E, W_hh, b_h, W_hy, b_y = init_params(H, 65, rng)
    params = [E, W_hh, b_h, W_hy, b_y]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    n = X.shape[0]
    for _ in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logits, hs = forward_batch(Xb, E, W_hh, b_h, W_hy, b_y)
            grads = backward_batch(Xb, yb, hs, E, W_hh, b_h, W_hy, b_y)
            # L2 regularization
            grads = [g + L2 * p for g, p in zip(grads, params)]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def eval_accuracy(X, y, params):
    E, W_hh, b_h, W_hy, b_y = params
    n = X.shape[0]
    correct = 0
    for s in range(0, n, BATCH):
        Xb, yb = X[s:s + BATCH], y[s:s + BATCH]
        logits, _ = forward_batch(Xb, E, W_hh, b_h, W_hy, b_y)
        correct += (logits.argmax(axis=1) == yb).sum()
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 65

    # Validation split: last 20% in file order
    n = X.shape[0]
    split = int(n * (1 - VAL_FRACTION))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_H = None
    best_lr = None

    # Grid search on validation
    for H in HIDDEN_SIZES:
        for lr in LEARNING_RATES:
            params = train_split(X_train, y_train, H, lr, rng)
            acc = eval_accuracy(X_val, y_val, params)
            if acc > best_acc:
                best_acc = acc
                best_params = params
                best_H = H
                best_lr = lr

    # Retrain on all data with best hyperparameters
    rng = np.random.default_rng(SEED)  # reset seed for reproducibility
    final_params = train_split(X, y, best_H, best_lr, rng)

    E, W_hh, b_h, W_hy, b_y = final_params
    d = X.shape[1]
    H = best_H
    magic = 0x524E4E01
    expected_size = 16 + 4 * (C * H + H * H + H + H * C + C)
    out = struct.pack("<4i", magic, d, H, C)
    out += E.astype("<f4").tobytes()
    out += W_hh.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += W_hy.astype("<f4").tobytes()
    out += b_y.astype("<f4").tobytes()
    assert len(out) == expected_size, f"size mismatch {len(out)} vs {expected_size}"
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (d=16). Output record: 1 byte (class index 0..64).
 * Weights format: magic 0x524E4E01, int32 d, H, C; float32 E[C][H], W_hh[H][H], b_h[H], W_hy[H][C], b_y[C]. */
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
    if (nw < 16 || hd[0] != 0x524E4E01) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 16 || C != 65 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * ((long)C * H + (long)H * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *E = (const float *)(hd + 4);
    const float *W_hh = E + (long)C * H;
    const float *b_h = W_hh + (long)H * H;
    const float *W_hy = b_h + H;
    const float *b_y = W_hy + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = (float *)calloc(H, sizeof(float));
    float *h_new = (float *)malloc(H * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < d; t++) {
            const float *e = E + (long)xi[t] * H;
            /* h_new = tanh(e + W_hh @ h + b_h) */
            for (int j = 0; j < H; j++) {
                float sum = e[j] + b_h[j];
                const float *w = W_hh + (long)j * H;
                for (int k2 = 0; k2 < H; k2++) sum += w[k2] * h[k2];
                h_new[j] = tanhf(sum);
            }
            float *tmp = h; h = h_new; h_new = tmp;
        }

        /* logits = W_hy @ h + b_y */
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            const float *w = W_hy + (long)c * H;
            for (int j = 0; j < H; j++) sum += w[j] * h[j];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```