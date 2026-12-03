```hypothesis
Family: label-rnn (simple recurrent network with tanh and character embeddings).
Why: The task is next-character prediction with 16-byte context. A small RNN can model sequential dependencies and generalize better than fixed-order n-grams, potentially beating the strong Kneser-Ney baseline (0.5157). If dev accuracy remains below 0.5157, it indicates the RNN's capacity or training data is insufficient to surpass carefully smoothed n-grams.
```

```python
"""label-rnn: simple RNN with embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy.
Hyperparameters chosen on last 20% of train.in (tuning split), then trained on all train."""
import json, math, struct, sys, os

import numpy as np

SEED = 1
# Hyperparameter grid for tuning split
HIDDEN_SIZES = [32, 64, 128]
LEARNING_RATES = [1e-3, 3e-3]
L2 = 1e-4
BATCH = 64
MAX_EPOCHS_TUNE = 20
MAX_EPOCHS_FULL = 80
SAMPLES_PER_EPOCH = 600000  # same as label-linear

rng = np.random.default_rng(SEED)

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy(logits, targets):
    # logits: (batch, C), targets: (batch,)
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(targets)), targets] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(len(targets)), targets] -= 1.0
    grad /= len(targets)
    return loss, grad

class RNN:
    def __init__(self, H, C, d=16):
        self.H = H
        self.C = C
        self.d = d
        # Xavier initialization
        self.E = (rng.uniform(-1, 1, (256, H)) * math.sqrt(6.0 / 256)).astype(np.float32)
        self.W_hh = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / H)).astype(np.float32)
        self.b_h = np.zeros(H, np.float32)
        self.W_hy = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        self.b_y = np.zeros(C, np.float32)
        # Adam state
        self.params = [self.E, self.W_hh, self.b_h, self.W_hy, self.b_y]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    def forward(self, X):
        # X: (batch, d) uint8
        batch = X.shape[0]
        h = np.zeros((batch, self.H), np.float32)
        for t in range(self.d):
            e = self.E[X[:, t]]  # (batch, H)
            h = np.tanh(h @ self.W_hh + e + self.b_h)
        logits = h @ self.W_hy + self.b_y
        return logits, h

    def backward(self, X, h, grad_logits):
        # grad_logits: (batch, C)
        batch = X.shape[0]
        # Output layer gradients
        grad_W_hy = h.T @ grad_logits
        grad_b_y = grad_logits.sum(axis=0)
        grad_h = grad_logits @ self.W_hy.T  # (batch, H)

        # Backprop through time
        grad_W_hh = np.zeros_like(self.W_hh)
        grad_b_h = np.zeros_like(self.b_h)
        grad_E = np.zeros_like(self.E)

        # We need to store all hidden states for BPTT. Recompute forward with storage.
        # Since d=16 is small, we can recompute.
        h_seq = []
        h_prev = np.zeros((batch, self.H), np.float32)
        for t in range(self.d):
            e = self.E[X[:, t]]
            a = h_prev @ self.W_hh + e + self.b_h
            h_t = np.tanh(a)
            h_seq.append((h_prev, e, a, h_t))
            h_prev = h_t

        grad_h_next = grad_h
        for t in reversed(range(self.d)):
            h_prev, e, a, h_t = h_seq[t]
            # derivative of tanh
            grad_a = grad_h_next * (1 - h_t * h_t)
            grad_b_h += grad_a.sum(axis=0)
            grad_W_hh += h_prev.T @ grad_a
            grad_E_idx = X[:, t]
            # accumulate embedding gradients
            for i in range(batch):
                grad_E[grad_E_idx[i]] += grad_a[i]
            grad_h_next = grad_a @ self.W_hh.T

        grads = [grad_E, grad_W_hh, grad_b_h, grad_W_hy, grad_b_y]
        # L2 regularization
        for i, p in enumerate(self.params):
            grads[i] += L2 * p
        return grads

    def adam_step(self, grads, lr):
        self.t += 1
        for i, (p, gr) in enumerate(zip(self.params, grads)):
            self.m[i] = 0.9 * self.m[i] + 0.1 * gr
            self.v[i] = 0.999 * self.v[i] + 0.001 * gr * gr
            m_hat = self.m[i] / (1 - 0.9 ** self.t)
            v_hat = self.v[i] / (1 - 0.999 ** self.t)
            p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)

    def save(self, path):
        # magic, d, H, C
        magic = 0x524E4E31  # 'RNN1'
        header = struct.pack("<4i", magic, self.d, self.H, self.C)
        # order: E, W_hh, b_h, W_hy, b_y
        body = b"".join(p.astype("<f4").tobytes() for p in self.params)
        open(path, "wb").write(header + body)

def evaluate(model, X, y):
    logits, _ = model.forward(X)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def train_model(X_train, y_train, X_val, y_val, H, lr, epochs):
    C = 65
    model = RNN(H, C)
    n = X_train.shape[0]
    steps_per_epoch = max(1, math.ceil(SAMPLES_PER_EPOCH / n))
    best_val = -1
    best_params = None
    for epoch in range(epochs):
        for _ in range(steps_per_epoch):
            idx = rng.permutation(n)
            for s in range(0, n, BATCH):
                batch_idx = idx[s:s+BATCH]
                Xb, yb = X_train[batch_idx], y_train[batch_idx]
                logits, h = model.forward(Xb)
                loss, grad_logits = softmax_cross_entropy(logits, yb)
                grads = model.backward(Xb, h, grad_logits)
                model.adam_step(grads, lr)
        val_acc = evaluate(model, X_val, y_val)
        if val_acc > best_val:
            best_val = val_acc
            best_params = [p.copy() for p in model.params]
    # restore best
    if best_params:
        model.params = best_params
    return model, best_val

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # tuning split: last 20%
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    best_acc = -1
    best_H = 64
    best_lr = 1e-3
    print("Tuning...", file=sys.stderr)
    for H in HIDDEN_SIZES:
        for lr in LEARNING_RATES:
            model, val_acc = train_model(X_train, y_train, X_val, y_val, H, lr, MAX_EPOCHS_TUNE)
            print(f"H={H} lr={lr} val_acc={val_acc:.4f}", file=sys.stderr)
            if val_acc > best_acc:
                best_acc = val_acc
                best_H = H
                best_lr = lr

    print(f"Best: H={best_H} lr={best_lr} val_acc={best_acc:.4f}", file=sys.stderr)
    # Retrain on full data
    model, _ = train_model(X, y, X_val, y_val, best_H, best_lr, MAX_EPOCHS_FULL)
    model.save(sys.argv[4])

if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    if (d != 16 || C != 65 || H <= 0 || H > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16 + 4L * (256L * H + (long)H * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *E = (const float *)(hd + 4);
    const float *W_hh = E + 256L * H;
    const float *b_h = W_hh + (long)H * H;
    const float *W_hy = b_h + H;
    const float *b_y = W_hy + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < d; t++) {
            const float *e = E + (long)xi[t] * H;
            for (int j = 0; j < H; j++) {
                float sum = e[j] + b_h[j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * W_hh[(long)k2 * H + j];
                h_new[j] = tanhf(sum);
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_hy[(long)j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```