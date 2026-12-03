```hypothesis
Family: label-interact (linear model with adjacent-pixel interactions).
Why: Optdigits pixels have strong local spatial correlations (strokes). Adding products of horizontally/vertically adjacent normalized pixels (112 interactions) gives a degree-2 polynomial that captures local structure while staying linear in the expanded features. This should beat plain linear (0.9613) at modest extra cost (112 mults/sample vs 640 for linear). Failure mode: if interactions add noise or overfit, dev accuracy ≤ label-linear.
```

```python
"""label-interact: linear logistic regression with adjacent-pixel interactions.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Hyperparameters chosen on last 20% of train.in (file order), then retrained on all.
Format: int32 magic 0x494E5443, d, n_inter, C; float32 mean[d], std[d]; uint8 pairs[n_inter][2];
float32 W[(d+n_inter)][C], b[C] (row-major)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR_GRID = [3e-3, 1e-3]
L2_GRID = [1e-4, 1e-3, 1e-2]
BATCH, SAMPLES, MAX_EPOCHS = 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_interactions(d):
    """Return list of (i,j) for horizontal and vertical adjacent pairs in 8x8 grid."""
    pairs = []
    for r in range(8):
        for c in range(8):
            idx = r * 8 + c
            if c < 7:
                pairs.append((idx, idx + 1))
            if r < 7:
                pairs.append((idx, idx + 8))
    return pairs


def normalize(X, mean, std):
    return (X - mean) / std


def add_interactions(Z, pairs):
    """Z: (n, d) normalized. Return (n, d + n_inter) with products appended."""
    n, d = Z.shape
    n_inter = len(pairs)
    out = np.empty((n, d + n_inter), dtype=np.float32)
    out[:, :d] = Z
    for k, (i, j) in enumerate(pairs):
        out[:, d + k] = Z[:, i] * Z[:, j]
    return out


def softmax_grad(logits, y):
    """logits (n, C), y (n,) -> gradient (n, C) of cross-entropy."""
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)


def train_lr(Z, y, C, lr, l2, rng):
    n, k = Z.shape
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)  # (batch, C)
            grad_W = z.T @ g + l2 * W
            grad_b = g.sum(axis=0)
            t += 1
            # Adam
            mW = 0.9 * mW + 0.1 * grad_W
            vW = 0.999 * vW + 0.001 * grad_W * grad_W
            mb = 0.9 * mb + 0.1 * grad_b
            vb = 0.999 * vb + 0.001 * grad_b * grad_b
            mW_hat = mW / (1 - 0.9 ** t)
            vW_hat = vW / (1 - 0.999 ** t)
            mb_hat = mb / (1 - 0.9 ** t)
            vb_hat = vb / (1 - 0.999 ** t)
            W -= lr * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= lr * mb_hat / (np.sqrt(vb_hat) + 1e-8)
    return W, b


def evaluate(Z, y, W, b):
    logits = Z @ W + b
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    pairs = build_interactions(d)
    n_inter = len(pairs)

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # Split: last 20% for tuning
    n = X.shape[0]
    split = int(n * 0.8)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    # Normalize on training portion only
    mean = X_tr.mean(axis=0).astype(np.float32)
    std = X_tr.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    Z_tr = normalize(X_tr.astype(np.float32), mean, std)
    Z_tr = add_interactions(Z_tr, pairs)
    Z_val = normalize(X_val.astype(np.float32), mean, std)
    Z_val = add_interactions(Z_val, pairs)

    rng = np.random.default_rng(SEED)
    best_acc, best_lr, best_l2 = -1, None, None
    for lr in LR_GRID:
        for l2 in L2_GRID:
            W, b = train_lr(Z_tr, y_tr, C, lr, l2, rng)
            acc = evaluate(Z_val, y_val, W, b)
            if acc > best_acc:
                best_acc, best_lr, best_l2 = acc, lr, l2

    # Retrain on all data with best hyperparameters
    mean_all = X.mean(axis=0).astype(np.float32)
    std_all = X.std(axis=0).astype(np.float32)
    std_all[std_all == 0] = 1.0
    Z_all = normalize(X.astype(np.float32), mean_all, std_all)
    Z_all = add_interactions(Z_all, pairs)
    rng = np.random.default_rng(SEED)
    W, b = train_lr(Z_all, y, C, best_lr, best_l2, rng)

    # Save weights
    magic = 0x494E5443  # "INTC"
    header = struct.pack("<4I", magic, d, n_inter, C)
    body = mean_all.astype("<f4").tobytes() + std_all.astype("<f4").tobytes()
    pairs_arr = np.array(pairs, dtype=np.uint8).flatten()
    body += pairs_arr.tobytes()
    body += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-interact inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (pixels). Output record: 1 byte (class 0..9).
 * Weights format: see train.py. */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x494E5443) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], n_inter = hd[2], C = hd[3];
    if (d != 64 || C < 1 || C > 256) { fprintf(stderr, "bad header dims\n"); return 3; }
    int K = d + n_inter;
    long expected = 16L + (long)d * 4 * 2 + (long)n_inter * 2 + (long)K * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 16);
    const float *std = mean + d;
    const uint8_t *pairs = (const uint8_t *)(std + d);
    const float *W = (const float *)(pairs + 2 * n_inter);
    const float *b = W + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* normalized pixels */
        for (int j = 0; j < d; j++) {
            feat[j] = (xi[j] - mean[j]) / std[j];
        }
        /* interactions */
        for (int p = 0; p < n_inter; p++) {
            int u = pairs[2 * p], v = pairs[2 * p + 1];
            feat[d + p] = feat[u] * feat[v];
        }
        /* linear scores */
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < K; f++) {
            float val = feat[f];
            const float *wf = W + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += val * wf[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```