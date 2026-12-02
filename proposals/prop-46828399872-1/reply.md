```hypothesis
Family: label-emb (positional embeddings + linear classifier)
Why: The task predicts the next character from 16 previous bytes. A linear model on one-hot features (label-linear) ignores interactions between positions and has 266k parameters. Position-specific embeddings of dimension 32 capture positional information and allow sharing of statistical strength across similar characters via a low-rank factorization (133k params), acting as regularization. This should improve generalization over label-linear while keeping inference fast (O(d*D + D*C) per item).
Failure: Dev accuracy ≤ 0.3375 (label-linear) or instructions per item > 2× label-linear.
```

```python
"""label-emb: positional embeddings + linear classifier for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, uses numpy only.
Trains on 80% of train.in (file order), validates on last 20% to choose epochs,
then retrains on all data for that many epochs.
Exports: magic 0x454D4244, int32 d,D,C; float32 emb[d][256][D], W_out[D][C], b_out[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen a priori; validation used only for early stopping)
D = 32            # embedding dimension
LR = 0.01         # Adam learning rate
L2 = 1e-4         # L2 regularization
BATCH = 64        # minibatch size
MAX_EPOCHS = 100  # maximum epochs
PATIENCE = 5      # early stopping patience
SEED = 1          # fixed seed for reproducibility

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, y):
    """Return gradient of softmax cross-entropy w.r.t. logits."""
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)

class Adam:
    def __init__(self, params, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr, self.beta1, self.beta2, self.eps = lr, beta1, beta2, eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        for i, (p, g) in enumerate(zip(params, grads)):
            g = g + L2 * p  # L2 regularization
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * (g * g)
            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

def train_epoch(X, y, emb, W_out, b_out, opt, rng):
    n = X.shape[0]
    order = rng.permutation(n)
    total_loss = 0.0
    for s in range(0, n, BATCH):
        idx = order[s:s + BATCH]
        xb, yb = X[idx], y[idx]
        # Forward
        # emb shape: (d, 256, D) -> gather for each position
        # xb: (batch, d)
        batch = xb.shape[0]
        h = np.zeros((batch, D), dtype=np.float32)
        for j in range(xb.shape[1]):
            h += emb[j, xb[:, j]]  # (batch, D)
        logits = h @ W_out + b_out  # (batch, C)
        # Loss (for monitoring)
        logits_max = logits.max(axis=1, keepdims=True)
        log_probs = logits - logits_max - np.log(np.exp(logits - logits_max).sum(axis=1, keepdims=True))
        total_loss += -log_probs[np.arange(batch), yb].sum()
        # Backward
        grad_logits = softmax_cross_entropy_grad(logits, yb).astype(np.float32)  # (batch, C)
        grad_W_out = h.T @ grad_logits  # (D, C)
        grad_b_out = grad_logits.sum(axis=0)  # (C,)
        grad_h = grad_logits @ W_out.T  # (batch, D)
        # Gradient for embeddings: scatter-add grad_h to positions
        grad_emb = np.zeros_like(emb)
        for j in range(xb.shape[1]):
            np.add.at(grad_emb[j], xb[:, j], grad_h)
        opt.step([emb, W_out, b_out], [grad_emb, grad_W_out, grad_b_out])
    return total_loss / n

def evaluate(X, y, emb, W_out, b_out):
    n = X.shape[0]
    correct = 0
    for s in range(0, n, BATCH):
        xb, yb = X[s:s+BATCH], y[s:s+BATCH]
        batch = xb.shape[0]
        h = np.zeros((batch, D), dtype=np.float32)
        for j in range(xb.shape[1]):
            h += emb[j, xb[:, j]]
        logits = h @ W_out + b_out
        pred = logits.argmax(axis=1)
        correct += (pred == yb).sum()
    return correct / n

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # Split: last 20% for validation (tuning split)
    n_train = int(0.8 * n)
    X_train, y_train = X[:n_train], y[:n_train]
    X_val, y_val = X[n_train:], y[n_train:]

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    # Xavier initialization for embeddings and W_out
    scale_emb = math.sqrt(6.0 / (256 + D))
    emb = (rng.uniform(-scale_emb, scale_emb, (d, 256, D))).astype(np.float32)
    scale_out = math.sqrt(6.0 / (D + C))
    W_out = (rng.uniform(-scale_out, scale_out, (D, C))).astype(np.float32)
    b_out = np.zeros(C, dtype=np.float32)

    # First run on training split to determine best epoch
    opt = Adam([emb, W_out, b_out], LR)
    best_val_acc = -1.0
    best_epoch = 0
    wait = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        train_epoch(X_train, y_train, emb, W_out, b_out, opt, rng)
        val_acc = evaluate(X_val, y_val, emb, W_out, b_out)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            wait = 0
            # Save best parameters
            best_emb, best_W_out, best_b_out = emb.copy(), W_out.copy(), b_out.copy()
        else:
            wait += 1
            if wait >= PATIENCE:
                break
    if best_epoch == 0:
        best_epoch = 1
        best_emb, best_W_out, best_b_out = emb, W_out, b_out

    # Retrain on full data for best_epoch epochs
    rng = np.random.default_rng(SEED)  # reset seed for reproducibility
    emb = (rng.uniform(-scale_emb, scale_emb, (d, 256, D))).astype(np.float32)
    W_out = (rng.uniform(-scale_out, scale_out, (D, C))).astype(np.float32)
    b_out = np.zeros(C, dtype=np.float32)
    opt = Adam([emb, W_out, b_out], LR)
    for _ in range(best_epoch):
        train_epoch(X, y, emb, W_out, b_out, opt, rng)

    # Write weights.bin
    magic = 0x454D4244  # "EMBD"
    header = struct.pack("<4i", magic, d, D, C)
    # Flatten in order: emb[d][256][D], W_out[D][C], b_out[C]
    out_bytes = header
    out_bytes += emb.astype("<f4").tobytes()
    out_bytes += W_out.astype("<f4").tobytes()
    out_bytes += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out_bytes)

if __name__ == "__main__":
    main()
```

```c
/* label-emb inference: ./infer weights.bin in.rec N
 * Each input record is d bytes (d=16); output is one byte (class index).
 * Weights format: magic 0x454D4244, int32 d,D,C; float32 emb[d][256][D], W_out[D][C], b_out[C]. */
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
    if (nw < 16 || hd[0] != 0x454D4244) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 16 || D <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *W_out = emb + (long)d * 256 * D;
    const float *b_out = W_out + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = (float *)malloc(sizeof(float) * D);
    float *scores = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, sizeof(float) * D);
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * D;
            for (int k = 0; k < D; k++) h[k] += e[k];
        }
        memcpy(scores, b_out, sizeof(float) * C);
        for (int k = 0; k < D; k++) {
            float hk = h[k];
            if (hk == 0.0f) continue;
            const float *w = W_out + (long)k * C;
            for (int c = 0; c < C; c++) scores[c] += hk * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(h); free(scores);
    return 0;
}
```