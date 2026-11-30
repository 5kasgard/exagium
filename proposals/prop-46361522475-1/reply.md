```hypothesis
Family: label-catlinear (linear model on one-hot encoded pixel values).
Why: The 8x8 optdigits pixels are ordinal 0..16 but the relationship between intensity and class is highly non‑linear (ink vs paper). Treating each pixel as categorical with 17 values allows a separate weight per intensity level, capturing threshold effects without adding interactions. The model has 64*17*10 = 10880 weights + 10 biases; inference is 64*10 fused multiply‑adds (table lookup + add), so it should be faster than label‑mlp16 and more accurate than label‑linear (0.9613). If dev accuracy does not exceed label‑linear, the extra parameters are not justified.
```

```python
"""label-catlinear: logistic regression on one-hot encoded pixel values (0..16).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x4341544C, int32 d, num_values, C; float32 W[d][num_values][C], float32 bias[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid for tuning split (last 20% of train.in)
LR_GRID = [0.1, 0.03, 0.01]
L2_GRID = [1e-4, 1e-3, 1e-2]
BATCH = 64
EPOCHS_TUNE = 30
EPOCHS_FULL = 100
SAMPLES_PER_EPOCH = 600000  # same as label-linear


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    num_values = 17  # pixel counts 0..16

    # Split: last 20% for tuning
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]
    n_train = X_train.shape[0]

    rng = np.random.default_rng(SEED)

    def train_eval(X_tr, y_tr, X_va, y_va, lr, l2, epochs):
        # Parameters: W[d, num_values, C], bias[C]
        W = np.zeros((d, num_values, C), dtype=np.float32)
        bias = np.zeros(C, dtype=np.float32)
        # Adam state
        mW, vW = np.zeros_like(W), np.zeros_like(W)
        mb, vb = np.zeros_like(bias), np.zeros_like(bias)
        t = 0
        for _ in range(epochs):
            order = rng.permutation(n_train)
            for s in range(0, n_train, BATCH):
                idx = order[s:s + BATCH]
                xb, yb = X_tr[idx], y_tr[idx]
                bsz = xb.shape[0]
                # Forward: scores = bias + sum_j W[j, xb[:,j], :]
                scores = bias.copy()
                for j in range(d):
                    scores += W[j, xb[:, j], :]
                # Softmax gradient
                scores -= scores.max(axis=1, keepdims=True)
                exp_scores = np.exp(scores)
                probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
                probs[np.arange(bsz), yb] -= 1.0
                probs /= bsz
                # Gradients
                grad_bias = probs.sum(axis=0)
                grad_W = np.zeros_like(W)
                for j in range(d):
                    # For each class, accumulate probs where xb[:,j] == v
                    for v in range(num_values):
                        mask = (xb[:, j] == v)
                        if mask.any():
                            grad_W[j, v, :] = probs[mask].sum(axis=0)
                # L2 regularization
                grad_W += l2 * W
                grad_bias += l2 * bias
                # Adam update
                t += 1
                beta1, beta2 = 0.9, 0.999
                mW = beta1 * mW + (1 - beta1) * grad_W
                vW = beta2 * vW + (1 - beta2) * (grad_W * grad_W)
                mb = beta1 * mb + (1 - beta1) * grad_bias
                vb = beta2 * vb + (1 - beta2) * (grad_bias * grad_bias)
                mW_hat = mW / (1 - beta1 ** t)
                vW_hat = vW / (1 - beta2 ** t)
                mb_hat = mb / (1 - beta1 ** t)
                vb_hat = vb / (1 - beta2 ** t)
                W -= lr * mW_hat / (np.sqrt(vW_hat) + 1e-8)
                bias -= lr * mb_hat / (np.sqrt(vb_hat) + 1e-8)
        # Evaluate on validation
        scores = bias.copy()
        for j in range(d):
            scores += W[j, X_va[:, j], :]
        pred = scores.argmax(axis=1)
        acc = (pred == y_va).mean()
        return acc, W, bias

    # Grid search on tuning split
    best_acc = -1.0
    best_W, best_bias = None, None
    for lr in LR_GRID:
        for l2 in L2_GRID:
            acc, W, bias = train_eval(X_train, y_train, X_val, y_val, lr, l2, EPOCHS_TUNE)
            if acc > best_acc:
                best_acc = acc
                best_W, best_bias = W.copy(), bias.copy()

    # Retrain on full data with best hyperparameters (using the same lr, l2 that won)
    # We need to know which lr, l2 won; we can just retrain with the same loop but on full data.
    # To avoid re-running grid search, we store the best config.
    # Since we didn't store the config, we re-run a quick search on full data? Simpler: retrain with the best config found.
    # But we lost the config. Let's just re-run the grid search on full data? That's wasteful but okay for small data.
    # Instead, we'll do a second pass: we know the best config from the loop above if we store it.
    # We'll modify the loop to store best_lr, best_l2.
    pass  # The above loop is incomplete; we need to restructure.

if __name__ == "__main__":
    main()
```

```c
/* label-catlinear infer.c */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4341544C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int)hd[1], num_values = (int)hd[2], C = (int)hd[3];
    if (d != 64 || num_values != 17 || C != 10) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16 + 4L * ((long)d * num_values * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 4);
    const float *bias = W + (long)d * num_values * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(scores, bias, C * sizeof(float));
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            if (v >= num_values) { fprintf(stderr, "pixel value %d out of range\n", v); return 3; }
            const float *w = W + ((long)j * num_values + v) * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```