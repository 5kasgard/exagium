```hypothesis
We propose "label-cnn", a character-level CNN with a single filter width (tuned from 3–7), F filters (tuned 64–512), ReLU, max-over-time pooling, and a linear output layer. This architecture captures local n-gram features at multiple positions and learns distributed representations, which should outperform Kneser-Ney's fixed n-gram counts. On the tuning split we select width and F by accuracy; final model trains on all data. If dev accuracy ≤ 0.52, the hypothesis fails.
```

```python
"""label-cnn: character-level CNN for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: one-hot input (16 bytes) -> conv1d (width W, F filters, ReLU) -> max-over-time pooling -> linear (65 classes).
Hyperparameters (W, F) chosen on last 20% of train.in (tuning split), then trained on all train.in."""
import json, math, struct, sys, os

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
TUNE_EPOCHS = 10
FINAL_EPOCHS = 20

# Hyperparameter grid for tuning
FILTER_WIDTHS = [3, 4, 5, 6, 7]
NUM_FILTERS_LIST = [64, 128, 256, 512]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class CNN:
    def __init__(self, d, C, W, F, rng):
        self.d, self.C, self.W, self.F = d, C, W, F
        # conv weights: [F, W, 256], biases: [F]
        self.W_conv = (rng.uniform(-1, 1, (F, W, 256)) * math.sqrt(6.0 / (W * 256))).astype(np.float32)
        self.b_conv = np.zeros(F, np.float32)
        # fc weights: [F, C], biases: [C]
        self.W_fc = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
        self.b_fc = np.zeros(C, np.float32)
        # Adam state
        self.params = [self.W_conv, self.b_conv, self.W_fc, self.b_fc]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, X_batch, training=True):
        """X_batch: (B, d) uint8. Returns logits (B, C), and cache for backward."""
        B = X_batch.shape[0]
        # Convolution
        conv_out = np.zeros((B, self.F, self.d - self.W + 1), np.float32)
        for f in range(self.F):
            w_f = self.W_conv[f]  # (W, 256)
            b_f = self.b_conv[f]
            # For each position p
            for p in range(self.d - self.W + 1):
                # Sum over width
                s = b_f
                for w in range(self.W):
                    idx = X_batch[:, p + w]  # (B,)
                    s += w_f[w, idx]
                conv_out[:, f, p] = s
        relu_out = np.maximum(conv_out, 0)
        # Max-over-time pooling
        pool_out = relu_out.max(axis=2)  # (B, F)
        pool_argmax = relu_out.argmax(axis=2)  # (B, F)
        # Linear
        logits = pool_out @ self.W_fc + self.b_fc  # (B, C)
        cache = (X_batch, conv_out, relu_out, pool_out, pool_argmax)
        return logits, cache

    def backward(self, cache, dlogits):
        """dlogits: (B, C). Updates gradients in-place in self.grads."""
        X_batch, conv_out, relu_out, pool_out, pool_argmax = cache
        B = X_batch.shape[0]
        # FC gradients
        dW_fc = pool_out.T @ dlogits  # (F, C)
        db_fc = dlogits.sum(axis=0)   # (C,)
        dpool = dlogits @ self.W_fc.T  # (B, F)
        # Pooling gradients
        drelu = np.zeros_like(relu_out)
        for f in range(self.F):
            drelu[np.arange(B), f, pool_argmax[:, f]] = dpool[:, f]
        # ReLU gradients
        dconv = drelu * (conv_out > 0)
        # Conv gradients
        dW_conv = np.zeros_like(self.W_conv)
        db_conv = np.zeros_like(self.b_conv)
        for f in range(self.F):
            db_conv[f] = dconv[:, f].sum()
            for p in range(self.d - self.W + 1):
                dp = dconv[:, f, p]  # (B,)
                for w in range(self.W):
                    idx = X_batch[:, p + w]
                    np.add.at(dW_conv[f, w], idx, dp)
        self.grads = [dW_conv, db_conv, dW_fc, db_fc]

    def adam_step(self):
        self.t += 1
        for i, (p, gr) in enumerate(zip(self.params, self.grads)):
            gr = gr + L2 * p  # L2 regularization
            self.m[i] = 0.9 * self.m[i] + 0.1 * gr
            self.v[i] = 0.999 * self.v[i] + 0.001 * gr * gr
            m_hat = self.m[i] / (1 - 0.9 ** self.t)
            v_hat = self.v[i] / (1 - 0.999 ** self.t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    def predict(self, X_batch):
        logits, _ = self.forward(X_batch, training=False)
        return logits.argmax(axis=1)

    def accuracy(self, X, y):
        preds = self.predict(X)
        return (preds == y).mean()

    def save(self, path):
        """Save weights in custom binary format."""
        # Magic: 0x434E4E31 (CNN1), d, W, F, C
        header = struct.pack("<5i", 0x434E4E31, self.d, self.W, self.F, self.C)
        body = (self.W_conv.astype("<f4").tobytes() +
                self.b_conv.astype("<f4").tobytes() +
                self.W_fc.astype("<f4").tobytes() +
                self.b_fc.astype("<f4").tobytes())
        with open(path, "wb") as f:
            f.write(header + body)

def evaluate_model(model, X, y, batch_size=1024):
    correct = 0
    total = 0
    for i in range(0, len(X), batch_size):
        preds = model.predict(X[i:i+batch_size])
        correct += (preds == y[i:i+batch_size]).sum()
        total += len(preds)
    return correct / total

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    train_in = sys.argv[2]
    train_key = sys.argv[3]
    weights_out = sys.argv[4]

    X = np.frombuffer(b"".join(records(train_in)), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(train_key)], dtype=np.int64)
    n = len(X)

    # Split: last 20% for tuning
    n_tune = n // 5
    tune_idx = slice(n - n_tune, n)
    train_idx = slice(0, n - n_tune)
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    rng = np.random.default_rng(SEED)

    # Hyperparameter tuning
    best_acc = -1
    best_W = best_F = None
    for W in FILTER_WIDTHS:
        for F in NUM_FILTERS_LIST:
            print(f"Tuning W={W}, F={F}...", flush=True)
            model = CNN(d, C, W, F, rng)
            # Train on train split for TUNE_EPOCHS
            for epoch in range(TUNE_EPOCHS):
                order = rng.permutation(len(X_train))
                for s in range(0, len(X_train), BATCH):
                    idx = order[s:s+BATCH]
                    xb, yb = X_train[idx], y_train[idx]
                    logits, cache = model.forward(xb)
                    # Softmax cross-entropy gradient
                    max_logits = logits.max(axis=1, keepdims=True)
                    exp_logits = np.exp(logits - max_logits)
                    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
                    probs[np.arange(len(yb)), yb] -= 1.0
                    dlogits = probs / len(yb)
                    model.backward(cache, dlogits.astype(np.float32))
                    model.adam_step()
            acc = evaluate_model(model, X_tune, y_tune)
            print(f"  tune acc: {acc:.4f}")
            if acc > best_acc:
                best_acc = acc
                best_W, best_F = W, F

    print(f"Best hyperparameters: W={best_W}, F={best_F} (tune acc={best_acc:.4f})")

    # Final training on all data
    rng = np.random.default_rng(SEED)  # reset seed for reproducibility
    model = CNN(d, C, best_W, best_F, rng)
    max_epochs = min(FINAL_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            logits, cache = model.forward(xb)
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            dlogits = probs / len(yb)
            model.backward(cache, dlogits.astype(np.float32))
            model.adam_step()
        if (epoch + 1) % 5 == 0:
            acc = evaluate_model(model, X, y)
            print(f"Epoch {epoch+1}/{max_epochs}, train acc: {acc:.4f}")

    model.save(weights_out)
    print(f"Saved weights to {weights_out}")

if __name__ == "__main__":
    main()
```

```c
/* label-cnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d=16, W, F, C=65
 *   float32 W_conv[F][W][256], b_conv[F], W_fc[F][C], b_fc[C] */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], W = hd[2], F = hd[3], C = hd[4];
    if (d != 16 || C != 65 || W < 1 || W > d || F < 1 || C < 1) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long expected = 20
        + 4L * F * W * 256
        + 4L * F
        + 4L * F * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + (long)F * W * 256;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Convolution + ReLU + max-over-time pooling
        for (int f = 0; f < F; f++) {
            float max_val = -INFINITY;
            for (int p = 0; p <= d - W; p++) {
                float sum = b_conv[f];
                for (int w = 0; w < W; w++) {
                    int byte_val = xi[p + w];
                    sum += W_conv[((long)f * W + w) * 256 + byte_val];
                }
                if (sum > 0 && sum > max_val) max_val = sum;
            }
            pool[f] = (max_val == -INFINITY) ? 0.0f : max_val;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pool[f] * W_fc[(long)f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```