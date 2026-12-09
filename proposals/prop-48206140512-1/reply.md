```hypothesis
Family: label-rnn (small character-level RNN with tanh recurrence).
Why: The task is next-character prediction from 16 bytes of context. Pure n-grams (label-kn) excel at local statistics but cannot integrate information across the full 16-byte window as effectively as a recurrent model that learns a compressed state. A tiny RNN (hidden size 64) adds only ~16k parameters, trains in seconds, and at inference costs ~2 matrix-vector multiplies per step (16 steps) — well below label-kn’s cost while capturing longer-range dependencies.
Failure signal: If dev accuracy ≤ 0.5157 or inference cost ≥ label-kn, the hypothesis is falsified.
```

```python
"""label-rnn: character-level RNN (tanh) for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: embedding (65->H), recurrent tanh (H->H), linear output (H->65).
Hyperparameters chosen on last 20% of train.in (validation), then retrained on all data.
Exported weights.bin format (little-endian):
  magic=0x524E4E31 ('RNN1'), int32: d=16, H, C=65
  float32 arrays in order: emb[65*H], Wx[H*H], Wh[H*H], bh[H], Wout[65*H], bout[65]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
VAL_EPOCHS = 5
FINAL_EPOCHS = 30
H_CANDIDATES = [32, 64, 96, 128]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def rnn_forward(params, X_batch):
    """X_batch: (B, 16) uint8 indices. Returns logits (B, 65) and cache for BPTT."""
    emb, Wx, Wh, bh, Wout, bout = params
    B, T = X_batch.shape
    H = Wh.shape[0]
    h = np.zeros((B, H), np.float32)
    hs = np.zeros((B, T, H), np.float32)
    for t in range(T):
        x_emb = emb[X_batch[:, t]]            # (B, H)
        pre = x_emb @ Wx.T + h @ Wh.T + bh    # (B, H)
        h = np.tanh(pre)
        hs[:, t] = h
    logits = h @ Wout.T + bout                # (B, 65)
    return logits, hs


def cross_entropy_grad(logits, y):
    """logits (B, C), y (B,) int. Returns dlogits (B, C)."""
    B = logits.shape[0]
    max_log = logits.max(axis=1, keepdims=True)
    exp_log = np.exp(logits - max_log)
    probs = exp_log / exp_log.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B


def rnn_backward(params, X_batch, y_batch, hs, dlogits):
    """Accumulate gradients into grads (same structure as params)."""
    emb, Wx, Wh, bh, Wout, bout = params
    B, T = X_batch.shape
    H = Wh.shape[0]
    C = Wout.shape[0]

    grads = [np.zeros_like(p) for p in params]

    # Output layer
    grads[4] = dlogits.T @ hs[:, -1]          # Wout: (C, H)
    grads[5] = dlogits.sum(axis=0)            # bout: (C,)

    # Backprop through time
    dh_next = dlogits @ Wout                  # (B, H)
    for t in reversed(range(T)):
        h = hs[:, t]
        dh = dh_next * (1.0 - h * h)          # tanh derivative
        # bh
        grads[3] += dh.sum(axis=0)
        # Wh
        if t == 0:
            h_prev = np.zeros((B, H), np.float32)
        else:
            h_prev = hs[:, t - 1]
        grads[2] += dh.T @ h_prev
        # Wx
        x_emb = emb[X_batch[:, t]]
        grads[1] += dh.T @ x_emb
        # emb
        dx_emb = dh @ Wx
        np.add.at(grads[0], X_batch[:, t], dx_emb)

        # propagate to previous step
        dh_next = dh @ Wh

    return grads


def adam_update(params, grads, state, t, lr=LR, beta1=0.9, beta2=0.999, eps=1e-8, l2=L2):
    for i, (p, g) in enumerate(zip(params, grads)):
        g = g + l2 * p
        m, v = state[i]
        m[:] = beta1 * m + (1 - beta1) * g
        v[:] = beta2 * v + (1 - beta2) * g * g
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)


def accuracy(params, X, y):
    logits, _ = rnn_forward(params, X)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def train_split(params, X_tr, y_tr, X_val, y_val, epochs, rng):
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = len(X_tr)
    best_val = -1.0
    best_params = None
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, hs = rnn_forward(params, xb)
            dlogits = cross_entropy_grad(logits, yb)
            grads = rnn_backward(params, xb, yb, hs, dlogits)
            t += 1
            adam_update(params, grads, state, t)
        val_acc = accuracy(params, X_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in params]
    return best_params, best_val


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]

    # Split: last 20% for validation
    n = len(X)
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    rng = np.random.default_rng(SEED)

    # Hyperparameter search on validation split
    best_H = H_CANDIDATES[0]
    best_val_acc = -1.0
    best_final_params = None

    for H in H_CANDIDATES:
        # Initialize parameters
        scale_emb = math.sqrt(3.0 / C)
        scale_rec = math.sqrt(3.0 / H)
        scale_out = math.sqrt(3.0 / H)
        emb = rng.uniform(-scale_emb, scale_emb, (C, H)).astype(np.float32)
        Wx = rng.uniform(-scale_rec, scale_rec, (H, H)).astype(np.float32)
        Wh = rng.uniform(-scale_rec, scale_rec, (H, H)).astype(np.float32)
        bh = np.zeros(H, np.float32)
        Wout = rng.uniform(-scale_out, scale_out, (C, H)).astype(np.float32)
        bout = np.zeros(C, np.float32)
        params = [emb, Wx, Wh, bh, Wout, bout]

        # Quick validation training
        val_params, val_acc = train_split(params, X_tr, y_tr, X_val, y_val, VAL_EPOCHS, rng)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_H = H
            best_final_params = val_params

    # Retrain on all data with best_H
    H = best_H
    scale_emb = math.sqrt(3.0 / C)
    scale_rec = math.sqrt(3.0 / H)
    scale_out = math.sqrt(3.0 / H)
    emb = rng.uniform(-scale_emb, scale_emb, (C, H)).astype(np.float32)
    Wx = rng.uniform(-scale_rec, scale_rec, (H, H)).astype(np.float32)
    Wh = rng.uniform(-scale_rec, scale_rec, (H, H)).astype(np.float32)
    bh = np.zeros(H, np.float32)
    Wout = rng.uniform(-scale_out, scale_out, (C, H)).astype(np.float32)
    bout = np.zeros(C, np.float32)
    params = [emb, Wx, Wh, bh, Wout, bout]

    # Train on full dataset
    X_full, y_full = X, y
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for ep in range(FINAL_EPOCHS):
        order = rng.permutation(len(X_full))
        for s in range(0, len(X_full), BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X_full[idx], y_full[idx]
            logits, hs = rnn_forward(params, xb)
            dlogits = cross_entropy_grad(logits, yb)
            grads = rnn_backward(params, xb, yb, hs, dlogits)
            t += 1
            adam_update(params, grads, state, t)

    # Save weights
    magic = 0x524E4E31  # 'RNN1'
    header = struct.pack("<4i", magic, d, H, C)
    blob = b""
    for p in params:
        blob += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + blob)


if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes (context). Output record: 1 byte (class index 0..64).
 * Weights format: magic=0x524E4E31, int32 d=16, H, C=65; float32 emb[C*H], Wx[H*H], Wh[H*H], bh[H], Wout[C*H], bout[C].
 * Single-threaded, no external libs, C11. */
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
    if (nw < 16 || hd[0] != 0x524E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 16 || C != 65 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 16 +
        4L * ( (long)C * H + (long)H * H + (long)H * H + H + (long)C * H + C );
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *emb = p; p += (long)C * H;
    const float *Wx = p; p += (long)H * H;
    const float *Wh = p; p += (long)H * H;
    const float *bh = p; p += H;
    const float *Wout = p; p += (long)C * H;
    const float *bout = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    float *tmp = malloc(sizeof(float) * H);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, sizeof(float) * H);
        for (int t = 0; t < d; t++) {
            const float *e = emb + (long)xi[t] * H;
            /* tmp = e @ Wx^T + h @ Wh^T + bh */
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k2 = 0; k2 < H; k2++) {
                    sum += e[k2] * Wx[(long)j * H + k2];
                    sum += h[k2] * Wh[(long)j * H + k2];
                }
                tmp[j] = tanhf(sum);
            }
            memcpy(h, tmp, sizeof(float) * H);
        }
        /* logits = h @ Wout^T + bout */
        for (int c = 0; c < C; c++) {
            float sum = bout[c];
            for (int j = 0; j < H; j++) sum += h[j] * Wout[(long)c * H + j];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(h); free(logits); free(tmp);
    return 0;
}
```