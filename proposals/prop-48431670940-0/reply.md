```hypothesis
Family: label-rbf (Radial Basis Function network with k-means centers and linear softmax head).
Why: The optdigits pixels have local correlations; RBF centers can capture non-linear manifolds better than a linear model. With few centers (e.g., 20-30) inference stays fast (O(K*d) per item) and training is deterministic via seeded k-means + convex softmax. If dev accuracy does not exceed label-linear (0.9613) or inference cost exceeds 2x label-linear, the family fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameter grid for tuning split
K_VALUES = [10, 20, 30, 40]
GAMMA_VALUES = [0.05, 0.1, 0.2, 0.5]
L2_VALUES = [1e-4, 1e-3, 1e-2]
SEED = 1
LR = 3e-3
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, K, rng, max_iter=100):
    """Lloyd's algorithm with k-means++ initialization."""
    n, d = X.shape
    centers = np.empty((K, d), dtype=np.float32)
    # k-means++
    idx = rng.integers(n)
    centers[0] = X[idx]
    for k in range(1, K):
        dists = ((X[:, None, :] - centers[:k, :]) ** 2).sum(axis=2).min(axis=1)
        probs = dists / dists.sum()
        idx = rng.choice(n, p=probs)
        centers[k] = X[idx]
    for _ in range(max_iter):
        dists = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = dists.argmin(axis=1)
        new_centers = np.zeros_like(centers)
        counts = np.zeros(K, dtype=np.int64)
        for i, l in enumerate(labels):
            new_centers[l] += X[i]
            counts[l] += 1
        for k in range(K):
            if counts[k] > 0:
                new_centers[k] /= counts[k]
            else:
                new_centers[k] = X[rng.integers(n)]
        if np.allclose(centers, new_centers):
            break
        centers = new_centers
    return centers


def rbf_features(X, centers, gamma):
    """Compute exp(-gamma * ||x - c||^2) for each center."""
    dists = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return np.exp(-gamma * dists).astype(np.float32)


def train_linear(Z, y, C, rng, lr=LR, l2=1e-4, batch=BATCH, max_epochs=MAX_EPOCHS, samples=SAMPLES):
    """Adam on softmax cross-entropy, linear model (no hidden layer)."""
    n, k = Z.shape
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(max_epochs, math.ceil(samples / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            G = (P / len(yy)).astype(np.float32)
            grads = [z.T @ G + l2 * W, G.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def accuracy(Z, y, W, b):
    S = Z @ W + b
    preds = S.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(X)

    # Split: last 20% for tuning
    n_tune = n // 5
    train_idx = slice(0, n - n_tune)
    tune_idx = slice(n - n_tune, n)

    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    # Normalize using training split statistics
    mu = X_train.mean(axis=0).astype(np.float32)
    sd = X_train.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_train_n = (X_train - mu) / sd
    X_tune_n = (X_tune - mu) / sd

    best_acc = -1.0
    best_hp = None
    best_centers = None
    best_W = None
    best_b = None

    rng = np.random.default_rng(SEED)

    for K in K_VALUES:
        for gamma in GAMMA_VALUES:
            for l2 in L2_VALUES:
                # Deterministic k-means per hyperparameter set
                centers = kmeans(X_train_n, K, rng)
                Z_train = rbf_features(X_train_n, centers, gamma)
                Z_tune = rbf_features(X_tune_n, centers, gamma)
                W, b = train_linear(Z_train, y_train, C, rng, l2=l2)
                acc = accuracy(Z_tune, y_tune, W, b)
                if acc > best_acc:
                    best_acc = acc
                    best_hp = (K, gamma, l2)
                    best_centers = centers
                    best_W = W
                    best_b = b

    print(f"Best hyperparams: K={best_hp[0]}, gamma={best_hp[1]}, l2={best_hp[2]}, tune_acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full dataset with best hyperparameters
    K, gamma, l2 = best_hp
    X_n = (X - mu) / sd
    centers = kmeans(X_n, K, rng)
    Z_full = rbf_features(X_n, centers, gamma)
    W, b = train_linear(Z_full, y, C, rng, l2=l2)

    # Write weights.bin
    # Format: magic(4), d(4), K(4), C(4), gamma(4), mean[d], std[d], centers[K*d], W[K*C], b[C] (all float32 little-endian)
    magic = 0x52424631  # 'RBF1'
    d = X.shape[1]
    out = struct.pack("<4i", magic, d, K, C)
    out += struct.pack("<f", gamma)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += best_centers.astype("<f4").tobytes()
    out += best_W.astype("<f4").tobytes()
    out += best_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* RBF network inference: ./infer weights.bin in.rec N */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x52424631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = (int)hd[1], K = (int)hd[2], C = (int)hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    const float *ptr = (const float *)(hd + 4);
    float gamma = *ptr++;
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *centers = ptr; ptr += (long)K * d;
    const float *W = ptr; ptr += (long)K * C;
    const float *b = ptr;
    long expected = 16 + 4 + 4L*d + 4L*d + 4L*K*d + 4L*K*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *rbf = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];
        for (int c = 0; c < K; c++) {
            float sum = 0.0f;
            const float *center = centers + (long)c * d;
            for (int j = 0; j < d; j++) {
                float diff = norm[j] - center[j];
                sum += diff * diff;
            }
            rbf[c] = expf(-gamma * sum);
        }
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int u = 0; u < K; u++) {
            float val = rbf[u];
            const float *w = W + (long)u * C;
            for (int c = 0; c < C; c++) scores[c] += val * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```