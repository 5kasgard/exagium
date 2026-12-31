```hypothesis
Family: dct-mlp. Compute a fixed orthonormal DCT on the 64-byte windows, standardize the first K coefficients, then feed them to a one-hidden-layer ReLU MLP (H units) with a softmax output. The DCT concentrates the sinusoidal signal energy into few coefficients, making spike, level-shift, and frequency-change anomalies easily separable with a small non-linear classifier. This should surpass label-linear (0.9695) and reach the featmlp range (0.9785+) at very low CPU cost (~3k instructions/item). If dev accuracy is below 0.97 the hypothesis fails.
```

```python
"""dct-mlp family: DCT features + one-hidden-layer ReLU MLP for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameter grid to search on the tuning split (last 20% of train.in)
K_CHOICES = [16, 32, 64]
H_CHOICES = [16, 32]
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def orthonormal_dct_matrix(n):
    """Return n x n orthonormal DCT-II matrix (float32)."""
    mat = np.zeros((n, n), dtype=np.float32)
    for k in range(n):
        scale = math.sqrt(1.0 / n) if k == 0 else math.sqrt(2.0 / n)
        for i in range(n):
            mat[k, i] = scale * math.cos(math.pi * k * (i + 0.5) / n)
    return mat


def standardize_fit(X):
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    return mean.astype(np.float32), std.astype(np.float32)


def standardize_apply(X, mean, std):
    return (X - mean) / std


def softmax_grad(logits, y):
    """logits: (B, C), y: (B,) int. Returns gradient wrt logits: (B, C)."""
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return (probs / B).astype(np.float32)


def train_mlp(X, y, K, H, C, rng, n_samples, max_epochs, batch, lr, l2):
    """Train MLP: input K -> ReLU(H) -> linear(C). Returns (W1, b1, W2, b2)."""
    n, _ = X.shape
    # He init for ReLU
    W1 = (rng.uniform(-1, 1, (K, H)) * math.sqrt(6.0 / K)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(max_epochs, math.ceil(n_samples / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            x, yy = X[idx], y[idx]
            # forward
            a1 = x @ W1 + b1          # (B, H)
            h = np.maximum(a1, 0)     # ReLU
            logits = h @ W2 + b2      # (B, C)
            # backward
            g2 = softmax_grad(logits, yy)                 # (B, C)
            grad_W2 = h.T @ g2 + l2 * W2                  # (H, C)
            grad_b2 = g2.sum(axis=0)                      # (C,)
            gh = g2 @ W2.T                                 # (B, H)
            gh[a1 <= 0] = 0                                # ReLU mask
            grad_W1 = x.T @ gh + l2 * W1                  # (K, H)
            grad_b1 = gh.sum(axis=0)                      # (H,)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def evaluate(X, y, params, K, H, C):
    W1, b1, W2, b2 = params
    a1 = X @ W1 + b1
    h = np.maximum(a1, 0)
    logits = h @ W2 + b2
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]  # 64
    # Convert bytes to float (0..255)
    X_float = X_bytes.astype(np.float32)

    # Full DCT matrix (64x64)
    DCT_full = orthonormal_dct_matrix(d)

    # Split: last 20% for tuning
    n = len(X_float)
    val_size = n // 5
    train_idx = slice(0, n - val_size)
    val_idx = slice(n - val_size, n)
    X_train, y_train = X_float[train_idx], y[train_idx]
    X_val, y_val = X_float[val_idx], y[val_idx]

    rng = np.random.default_rng(SEED)

    best_acc = -1.0
    best_K = best_H = None
    best_params = None
    best_mean = best_std = None

    for K in K_CHOICES:
        # Take first K rows of DCT
        DCT_K = DCT_full[:K]
        # Project
        X_train_dct = X_train @ DCT_K.T
        X_val_dct = X_val @ DCT_K.T
        # Standardize on train
        mean, std = standardize_fit(X_train_dct)
        X_train_std = standardize_apply(X_train_dct, mean, std)
        X_val_std = standardize_apply(X_val_dct, mean, std)

        for H in H_CHOICES:
            params = train_mlp(X_train_std, y_train, K, H, C, rng,
                               SAMPLES, MAX_EPOCHS, BATCH, LR, L2)
            acc = evaluate(X_val_std, y_val, params, K, H, C)
            if acc > best_acc:
                best_acc = acc
                best_K, best_H = K, H
                best_params = params
                best_mean, best_std = mean, std
                best_DCT_K = DCT_K.copy()

    print(f"Selected K={best_K}, H={best_H}, val_acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on all data with best hyperparameters
    X_all_dct = X_float @ best_DCT_K.T
    mean_all, std_all = standardize_fit(X_all_dct)
    X_all_std = standardize_apply(X_all_dct, mean_all, std_all)
    final_params = train_mlp(X_all_std, y, best_K, best_H, C, rng,
                             SAMPLES, MAX_EPOCHS, BATCH, LR, L2)

    # Export weights
    # Format: magic, d, K, H, C
    # float32: DCT_K (K*d), mean (K), std (K), W1 (K*H), b1 (H), W2 (H*C), b2 (C)
    magic = 0x4443544D  # "DCTM"
    W1, b1, W2, b2 = final_params
    header = struct.pack("<5i", magic, d, best_K, best_H, C)
    body = (
        best_DCT_K.astype("<f4").tobytes() +
        mean_all.astype("<f4").tobytes() +
        std_all.astype("<f4").tobytes() +
        W1.astype("<f4").tobytes() +
        b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() +
        b2.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* dct-mlp inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (nw < 20 || hd[0] != 0x4443544D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], H = hd[3], C = hd[4];
    if (d != 64 || C != 2 || K <= 0 || K > 64 || H <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 20L + 4L * ((long)K * d + K + K + (long)K * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *DCT = ptr; ptr += (long)K * d;
    const float *mean = ptr; ptr += K;
    const float *std = ptr; ptr += K;
    const float *W1 = ptr; ptr += (long)K * H;
    const float *b1 = ptr; ptr += H;
    const float *W2 = ptr; ptr += (long)H * C;
    const float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_vec = malloc(sizeof(float) * d);
    float *dct_coeff = malloc(sizeof(float) * K);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // convert to float
        for (int j = 0; j < d; j++) in_vec[j] = (float)xi[j];
        // DCT projection
        for (int u = 0; u < K; u++) {
            float sum = 0.0f;
            const float *row = DCT + (long)u * d;
            for (int j = 0; j < d; j++) sum += in_vec[j] * row[j];
            dct_coeff[u] = (sum - mean[u]) / std[u];
        }
        // Hidden layer with ReLU
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int u = 0; u < K; u++) sum += dct_coeff[u] * W1[(long)u * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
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