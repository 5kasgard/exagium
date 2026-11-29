```hypothesis
Family: label-fm (Factorization Machine with per-class parameters).
Why: FM captures pairwise feature interactions efficiently via low-rank vectors, which is crucial for tabular data like Adult where feature combinations (e.g., education×occupation) are predictive. It is more expressive than linear models but faster than trees or MLPs.
Failure: If dev accuracy ≤ 0.8524 (label-linear) or inference cost exceeds label-linear by >2x, the model does not justify its complexity.
```

```python
"""Factorization Machine for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Exports: magic 0x464D4C31, d, k, C; float32 bias[C], linear[C][d][256], inter[C][d][256][k]."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid (tuned on last 20% of train.in)
K_CHOICES = [4, 8, 16]
LR_CHOICES = [0.01, 0.005]
L2 = 1e-4
EPOCHS = 30
BATCH = 256
SEED = 1
VAL_FRACTION = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(d, k, C, rng):
    # bias: (C,)
    # linear: (C, d, 256)
    # inter: (C, d, 256, k)
    scale_lin = math.sqrt(6.0 / (d * 256))
    scale_inter = math.sqrt(6.0 / k)
    bias = np.zeros(C, np.float32)
    linear = (rng.uniform(-1, 1, (C, d, 256)) * scale_lin).astype(np.float32)
    inter = (rng.uniform(-1, 1, (C, d, 256, k)) * scale_inter).astype(np.float32)
    return bias, linear, inter

def forward(X, bias, linear, inter):
    """X: (B, d) uint8. Returns scores (B, C)."""
    B, d = X.shape
    C = bias.shape[0]
    k = inter.shape[3]
    scores = np.zeros((B, C), np.float32)
    for c in range(C):
        scores[:, c] = bias[c]
        sum_v = np.zeros((B, k), np.float32)
        sum_v2 = np.zeros((B, k), np.float32)
        for j in range(d):
            vals = X[:, j]
            scores[:, c] += linear[c, j, vals]
            v = inter[c, j, vals]  # (B, k)
            sum_v += v
            sum_v2 += v * v
        scores[:, c] += 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)
    return scores

def loss_grad(scores, y):
    """Cross-entropy gradient w.r.t. scores. scores (B, C), y (B,) int.
    Returns grad_scores (B, C) = (softmax - one_hot) / B."""
    B = scores.shape[0]
    max_s = scores.max(axis=1, keepdims=True)
    exp_s = np.exp(scores - max_s)
    probs = exp_s / exp_s.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B

def backward(X, grad_scores, linear, inter, l2):
    """Compute gradients for linear and inter. Returns (grad_linear, grad_inter).
    grad_linear: (C, d, 256), grad_inter: (C, d, 256, k)."""
    B, d = X.shape
    C = grad_scores.shape[1]
    k = inter.shape[3]
    grad_linear = np.zeros_like(linear)
    grad_inter = np.zeros_like(inter)
    for c in range(C):
        g = grad_scores[:, c]  # (B,)
        # linear gradients
        for j in range(d):
            vals = X[:, j]
            np.add.at(grad_linear[c, j], vals, g)
        # interaction gradients
        # First compute sum_v for each sample (B, k)
        sum_v = np.zeros((B, k), np.float32)
        for j in range(d):
            vals = X[:, j]
            sum_v += inter[c, j, vals]
        # Now for each feature, accumulate gradient
        for j in range(d):
            vals = X[:, j]
            v = inter[c, j, vals]  # (B, k)
            # grad for inter[c, j, vals, f] += g[:, None] * (sum_v - v)
            # Use np.add.at for each feature index
            for f in range(k):
                # We can vectorize over f by doing outer product? k is small, loop is fine.
                delta = g * (sum_v[:, f] - v[:, f])  # (B,)
                np.add.at(grad_inter[c, j, :, f], vals, delta)
    # Add L2 regularization
    grad_linear += l2 * linear
    grad_inter += l2 * inter
    return grad_linear, grad_inter

def adam_update(params, grads, state, t, lr):
    """params, grads, state are lists of arrays. Adam with beta1=0.9, beta2=0.999."""
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for i, (p, gr) in enumerate(zip(params, grads)):
        m, v = state[i]
        m *= beta1; m += (1 - beta1) * gr
        v *= beta2; v += (1 - beta2) * gr * gr
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)

def train_model(X, y, k, lr, l2, epochs, batch, seed):
    n, d = X.shape
    C = len(np.unique(y))
    rng = np.random.default_rng(seed)
    bias, linear, inter = init_params(d, k, C, rng)
    params = [bias, linear, inter]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            Xb, yb = X[idx], y[idx]
            scores = forward(Xb, bias, linear, inter)
            grad_scores = loss_grad(scores, yb)
            grad_linear, grad_inter = backward(Xb, grad_scores, linear, inter, l2)
            grad_bias = grad_scores.sum(axis=0)
            t += 1
            adam_update([bias, linear, inter], [grad_bias, grad_linear, grad_inter], state, t, lr)
    return bias, linear, inter

def evaluate(X, y, bias, linear, inter):
    scores = forward(X, bias, linear, inter)
    preds = scores.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]
    val_size = int(n * VAL_FRACTION)
    train_X, train_y = X[:-val_size], y[:-val_size]
    val_X, val_y = X[-val_size:], y[-val_size:]

    best_acc = -1
    best_k = K_CHOICES[0]
    best_lr = LR_CHOICES[0]
    for k in K_CHOICES:
        for lr in LR_CHOICES:
            bias, linear, inter = train_model(train_X, train_y, k, lr, L2, EPOCHS, BATCH, SEED)
            acc = evaluate(val_X, val_y, bias, linear, inter)
            if acc > best_acc:
                best_acc = acc
                best_k = k
                best_lr = lr

    # Retrain on full data with best hyperparameters
    bias, linear, inter = train_model(X, y, best_k, best_lr, L2, EPOCHS, BATCH, SEED)

    # Write weights.bin
    # Header: magic, d, k, C
    magic = 0x464D4C31  # "FML1"
    header = struct.pack("<4i", magic, d, best_k, C)
    # Flatten arrays in order: bias, linear, inter
    out = header
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += inter.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || k < 1) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected_floats = 1L * C + 1L * C * d * 256 + 1L * C * d * 256 * k;
    if (nw != 16 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *inter = linear + 1L * C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k_rec; const unsigned char *xi = next_rec(x, nx, &pos, &k_rec);
        if ((int)k_rec != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k_rec, d); return 3; }

        float best_score = -1e30f;
        unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            float score = bias[c];
            float sum_v[16];  // k <= 16 in practice
            float sum_v2[16];
            for (int f = 0; f < k; f++) { sum_v[f] = 0.0f; sum_v2[f] = 0.0f; }
            for (int j = 0; j < d; j++) {
                int v = xi[j];
                score += linear[((long)c * d + j) * 256 + v];
                const float *vec = inter + ((long)c * d + j) * 256 * k + (long)v * k;
                for (int f = 0; f < k; f++) {
                    float val = vec[f];
                    sum_v[f] += val;
                    sum_v2[f] += val * val;
                }
            }
            for (int f = 0; f < k; f++) {
                score += 0.5f * (sum_v[f] * sum_v[f] - sum_v2[f]);
            }
            if (score > best_score) {
                best_score = score;
                best_class = (unsigned char)c;
            }
        }
        out_byte = best_class;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```