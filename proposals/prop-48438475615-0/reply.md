```hypothesis
Family: label-pool (linear on pixels + spatial pooling). Optdigits 8x8 digits have strong local spatial structure; 2x2 and 4x4 average pooling adds 20 shift-invariant features that capture strokes/shape at multiple scales. A linear model on 84 ordinal features (64 raw + 16 2x2-pooled + 4 4x4-pooled) should beat label-linear (0.9613) by exploiting spatial coherence while keeping inference ultra-fast (same lookup-table scheme, ~1000 Ir/item). Failure: if pooling adds noise or linear separation remains insufficient, accuracy stays ≤0.9613.
```
```python
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning on last 20% of train.in
LR_GRID = [1e-3, 3e-3, 1e-2]
L2_GRID = [1e-5, 1e-4, 1e-3]
SEED = 1
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

MAGIC = 0x504F4F4C  # 'POOL' little-endian
D_RAW = 64
D_POOL2 = 16
D_POOL4 = 4
D_TOTAL = D_RAW + D_POOL2 + D_POOL4  # 84
C = 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_pooled(X_raw):
    """X_raw: (n, 64) uint8. Returns (n, 20) uint8 pooled features."""
    n = X_raw.shape[0]
    X_img = X_raw.reshape(n, 8, 8).astype(np.uint16)
    # 2x2 average pooling, stride 2 -> 4x4 = 16 features
    pool2 = (X_img[:, 0::2, 0::2] + X_img[:, 0::2, 1::2] +
             X_img[:, 1::2, 0::2] + X_img[:, 1::2, 1::2] + 2) // 4
    # 4x4 average pooling, stride 4 -> 2x2 = 4 features
    pool4 = (X_img[:, 0:4, 0:4].sum(axis=(1, 2)) +
             X_img[:, 0:4, 4:8].sum(axis=(1, 2)) +
             X_img[:, 4:8, 0:4].sum(axis=(1, 2)) +
             X_img[:, 4:8, 4:8].sum(axis=(1, 2)) + 8) // 16
    pool2_flat = pool2.reshape(n, D_POOL2).astype(np.uint8)
    pool4_flat = pool4.reshape(n, D_POOL4).astype(np.uint8)
    return np.concatenate([pool2_flat, pool4_flat], axis=1)


def encode_ordinal(X, means, stds):
    """X: (n, d) uint8, means/stds: (d,). Returns (n, d) float32 z-scored."""
    return ((X.astype(np.float32) - means) / stds).astype(np.float32)


def train_lr(Z, y, lr, l2, rng, epochs, batch):
    """Logistic regression with Adam. Z: (n, d), y: (n,). Returns W (d, C), b (C)."""
    n, d = Z.shape
    W = np.zeros((d, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + l2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b


def evaluate(Z, y, W, b):
    logits = Z @ W + b
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D_RAW)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_raw.shape[0]

    # Compute pooled features for all data
    X_pool = compute_pooled(X_raw)  # (n, 20)
    X_full = np.concatenate([X_raw, X_pool], axis=1)  # (n, 84)

    # Split: last 20% for tuning (by file order)
    n_train = int(0.8 * n)
    idx_train = np.arange(n_train)
    idx_val = np.arange(n_train, n)

    X_tr, y_tr = X_full[idx_train], y[idx_train]
    X_val, y_val = X_full[idx_val], y[idx_val]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_lr = LR_GRID[0]
    best_l2 = L2_GRID[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_train))

    # Hyperparameter tuning
    for lr in LR_GRID:
        for l2 in L2_GRID:
            # Compute encoding stats on train split only
            means = X_tr.mean(axis=0).astype(np.float64)
            stds = X_tr.std(axis=0).astype(np.float64)
            stds[stds == 0] = 1.0

            Z_tr = encode_ordinal(X_tr, means, stds)
            Z_val = encode_ordinal(X_val, means, stds)

            W, b = train_lr(Z_tr, y_tr, lr, l2, rng, epochs, BATCH)
            acc = evaluate(Z_val, y_val, W, b)

            if acc > best_acc:
                best_acc = acc
                best_lr, best_l2 = lr, l2

    # Retrain on all data with best hyperparams
    means = X_full.mean(axis=0).astype(np.float64)
    stds = X_full.std(axis=0).astype(np.float64)
    stds[stds == 0] = 1.0
    Z_all = encode_ordinal(X_full, means, stds)

    rng = np.random.default_rng(SEED)
    epochs_all = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W, b = train_lr(Z_all, y, best_lr, best_l2, rng, epochs_all, BATCH)

    # Build lookup tables T[j][v] = encoding_j(v) * W[j] for v=0..255
    # encoding_j(v) = (v - mean_j) / std_j
    T = np.zeros((D_TOTAL, 256, C), dtype=np.float32)
    for j in range(D_TOTAL):
        enc = (np.arange(256, dtype=np.float32) - means[j]) / stds[j]
        T[j] = enc[:, None] * W[j]  # (256, C)

    # Pack weights: magic, d, H=0, C, then T[d][256][C], then b[C]
    hdr = struct.pack("<4i", MAGIC, D_TOTAL, 0, C)
    body = T.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(hdr + body)


if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 16 || hd[0] != 0x504F4F4C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 84 || H != 0 || C != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * d * 256 * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *b = T + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    float *feat = malloc(sizeof(float) * d);  /* not needed, we use T directly */

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* Accumulate bias */
        for (int c = 0; c < C; c++) acc[c] = b[c];

        /* Raw 64 pixels: j = 0..63 */
        for (int j = 0; j < 64; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }

        /* 2x2 pooling: 16 features, j = 64..79 */
        int pool_idx = 64;
        for (int r = 0; r < 4; r++) {
            for (int c2 = 0; c2 < 4; c2++) {
                int p0 = (r*2)*8 + c2*2;
                int p1 = p0 + 1;
                int p2 = p0 + 8;
                int p3 = p0 + 9;
                int sum = xi[p0] + xi[p1] + xi[p2] + xi[p3];
                int v = (sum + 2) >> 2;  // round avg
                const float *t = T + ((long)pool_idx * 256 + v) * C;
                for (int c = 0; c < C; c++) acc[c] += t[c];
                pool_idx++;
            }
        }

        /* 4x4 pooling: 4 features, j = 80..83 */
        for (int r = 0; r < 2; r++) {
            for (int c2 = 0; c2 < 2; c2++) {
                int sum = 0;
                for (int dr = 0; dr < 4; dr++) {
                    for (int dc = 0; dc < 4; dc++) {
                        int idx = (r*4 + dr)*8 + c2*4 + dc;
                        sum += xi[idx];
                    }
                }
                int v = (sum + 8) >> 4;  // round avg
                const float *t = T + ((long)pool_idx * 256 + v) * C;
                for (int c = 0; c < C; c++) acc[c] += t[c];
                pool_idx++;
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```