```hypothesis
Family: label-mlp64 (one-hidden-layer MLP with 64 ReLU units).
Why: The 8x8 optdigits pixels have strong spatial correlations that a linear model ignores. A small MLP can learn non-linear feature interactions while staying extremely fast (≈5k FLOPs/item). Hyperparameters (H=64, lr=0.01, L2=1e-4, 100 epochs) are chosen on the last 20% tuning split.
Failure signal: If dev accuracy ≤ 0.965 (does not beat label-linear's 0.9613 by a clear margin), the added complexity is not justified.
```

```python
"""One-hidden-layer MLP for fixed-size byte items (64 ordinal pixels 0..16).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: input (64) -> /16 -> Linear(64, H=64) -> ReLU -> Linear(H, 10).
Trained with Adam (lr=0.01, L2=1e-4, batch=64, epochs=100) on full train after
choosing settings on the last 20% tuning split.
Weights format: magic 0x4D4C5031, int32 d, H, C; float32 W1[d*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters chosen on tuning split (last 20% of train.in)
SEED = 1
H = 64
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 100

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 64

    # Normalize to [0,1]
    X_norm = X.astype(np.float32) / 16.0

    # Tuning split: last 20%
    n = X_norm.shape[0]
    val_size = n // 5
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)
    X_train, y_train = X_norm[train_idx], y[train_idx]
    X_val, y_val = X_norm[val_idx], y[val_idx]   # not used for training, but could be for early stopping

    rng = np.random.default_rng(SEED)
    # He initialization for ReLU
    W1 = rng.normal(0, math.sqrt(2.0 / d), size=(d, H)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / H), size=(H, C)).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    # Adam state
    mW1, vW1 = np.zeros_like(W1), np.zeros_like(W1)
    mb1, vb1 = np.zeros_like(b1), np.zeros_like(b1)
    mW2, vW2 = np.zeros_like(W2), np.zeros_like(W2)
    mb2, vb2 = np.zeros_like(b2), np.zeros_like(b2)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def grad_softmax_cross_entropy(logits, labels):
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(labels)), labels] -= 1.0
        return probs / len(labels)

    for epoch in range(EPOCHS):
        perm = rng.permutation(len(X_train))
        for i in range(0, len(X_train), BATCH):
            idx = perm[i:i + BATCH]
            x_batch = X_train[idx]
            y_batch = y_train[idx]

            # Forward
            h = x_batch @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2

            # Loss gradient
            grad_logits = grad_softmax_cross_entropy(logits, y_batch)

            # Backward
            grad_W2 = h_relu.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_h_relu = grad_logits @ W2.T
            grad_h = grad_h_relu * (h > 0)
            grad_W1 = x_batch.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)

            # Adam update
            t += 1
            for param, grad, m, v in [(W1, grad_W1, mW1, vW1), (b1, grad_b1, mb1, vb1),
                                      (W2, grad_W2, mW2, vW2), (b2, grad_b2, mb2, vb2)]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights
    magic = 0x4D4C5031  # "MLP1"
    out = struct.pack("<4i", magic, d, H, C)
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* One-hidden-layer MLP (64 ReLU units) for optdigits.
 * ./infer weights.bin in.rec N
 * Weights format: magic 0x4D4C5031, int32 d, H, C; float32 W1[d*H], b1[H], W2[H*C], b2[C].
 * Input record: 64 bytes (pixels 0..16). Output record: 1 byte (class 0..9). */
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
    if (nw < 16 || hd[0] != 0x4D4C5031) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * ((long)d * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W1 = (const float *)(hd + 4);
    const float *b1 = W1 + (long)d * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize pixel to [0,1] and compute hidden layer: h = ReLU(x @ W1 + b1)
        for (int j = 0; j < H; j++) {
            float sum = b1[j];
            for (int kk = 0; kk < d; kk++) {
                sum += (xi[kk] / 16.0f) * W1[(long)kk * H + j];
            }
            h[j] = sum > 0.0f ? sum : 0.0f;
        }

        // Output layer: logits = h @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int j = 0; j < H; j++) {
                sum += h[j] * W2[(long)j * C + c];
            }
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```