```hypothesis
Family: label-mlp32 (one-hidden-layer MLP with 32 ReLU units).
Why: Optdigits has 64 ordinal pixel features; a small MLP captures non-linear interactions better than linear models while staying fast (≈2k FLOPs/item). 32 units balance capacity and overfitting on 2867 samples.
Failure sign: Dev accuracy ≤ 0.9613 (label-linear) or inference cost ≥ label-linear (5059 Ir/item).
```

```python
import json, math, struct, sys

import numpy as np

# Fixed seed for reproducibility
SEED = 1
# Grid search space (chosen on tuning split)
H_CHOICES = [16, 32, 64]
LR_CHOICES = [0.01, 0.001, 0.0001]
# Training hyperparameters
L2 = 1e-4
BATCH = 64
GRID_EPOCHS = 50
FINAL_EPOCHS = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def normalize(X, mean=None, std=None):
    if mean is None:
        mean = X.mean(axis=0).astype(np.float32)
    if std is None:
        std = X.std(axis=0).astype(np.float32)
        std[std == 0] = 1.0
    return (X - mean) / std, mean, std


def train_mlp(X, y, H, LR, epochs, rng, mean, std):
    n, d = X.shape
    C = 10
    X_norm = (X - mean) / std
    # Xavier initialization
    W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    # Adam state
    mW1, vW1 = np.zeros_like(W1), np.zeros_like(W1)
    mb1, vb1 = np.zeros_like(b1), np.zeros_like(b1)
    mW2, vW2 = np.zeros_like(W2), np.zeros_like(W2)
    mb2, vb2 = np.zeros_like(b2), np.zeros_like(b2)
    beta1, beta2 = 0.9, 0.999
    eps = 1e-8
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]
            yy = y[idx]
            # Forward
            h = x @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            probs /= len(yy)
            # Backward
            grad_W2 = h_relu.T @ probs + L2 * W2
            grad_b2 = probs.sum(axis=0)
            grad_h = probs @ W2.T
            grad_h[h <= 0] = 0
            grad_W1 = x.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)
            # Adam update
            t += 1
            for param, grad, m, v in [(W1, grad_W1, mW1, vW1), (b1, grad_b1, mb1, vb1),
                                      (W2, grad_W2, mW2, vW2), (b2, grad_b2, mb2, vb2)]:
                m *= beta1
                m += (1 - beta1) * grad
                v *= beta2
                v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)
    return W1, b1, W2, b2


def evaluate(X, y, W1, b1, W2, b2, mean, std):
    X_norm = (X - mean) / std
    h = X_norm @ W1 + b1
    h_relu = np.maximum(h, 0)
    logits = h_relu @ W2 + b2
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    n = X.shape[0]

    # Tuning split: last 20% in file order
    split = int(0.8 * n)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    # Compute normalization on training portion
    _, mean_train, std_train = normalize(X_train)

    # Grid search on tuning split
    best_acc = -1.0
    best_H = H_CHOICES[0]
    best_LR = LR_CHOICES[0]
    for i, H in enumerate(H_CHOICES):
        for j, LR in enumerate(LR_CHOICES):
            # Deterministic seed per configuration
            rng = np.random.default_rng(SEED + i * len(LR_CHOICES) + j)
            W1, b1, W2, b2 = train_mlp(X_train, y_train, H, LR, GRID_EPOCHS, rng, mean_train, std_train)
            acc = evaluate(X_val, y_val, W1, b1, W2, b2, mean_train, std_train)
            if acc > best_acc or (acc == best_acc and (H < best_H or (H == best_H and LR < best_LR))):
                best_acc = acc
                best_H = H
                best_LR = LR

    # Retrain on full data with best settings
    _, mean_full, std_full = normalize(X)
    rng = np.random.default_rng(SEED)
    W1, b1, W2, b2 = train_mlp(X, y, best_H, best_LR, FINAL_EPOCHS, rng, mean_full, std_full)

    # Write weights.bin
    # Magic: 0x4D4C5033 ('MLP3')
    magic = 0x4D4C5033
    out = struct.pack("<4i", magic, d, best_H, C)
    out += mean_full.astype("<f4").tobytes()
    out += std_full.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-mlp32 inference: ./infer weights.bin in.rec N */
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
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4D4C5033) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * d + 4L * d + 4L * d * H + 4L * H + 4L * H * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *W1 = std + d;
    const float *b1 = W1 + (long)d * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* hidden = ReLU( (x - mean)/std * W1 + b1 ) */
        for (int h = 0; h < H; h++) hidden[h] = b1[h];
        for (int j = 0; j < d; j++) {
            float x_norm = (xi[j] - mean[j]) / std[j];
            const float *w = W1 + (long)j * H;
            for (int h = 0; h < H; h++) hidden[h] += x_norm * w[h];
        }
        for (int h = 0; h < H; h++) if (hidden[h] < 0.0f) hidden[h] = 0.0f;

        /* logits = hidden * W2 + b2 */
        for (int c = 0; c < C; c++) logits[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float hv = hidden[h];
            const float *w = W2 + (long)h * C;
            for (int c = 0; c < C; c++) logits[c] += hv * w[c];
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```