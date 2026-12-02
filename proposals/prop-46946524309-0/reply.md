```hypothesis
Family: label-pcalin (PCA + linear). Reduces 64 pixels to K principal components then logistic regression.
PCA captures global stroke patterns; linear layer is fast. Tuning K on last 20% of train balances accuracy/cost.
If dev accuracy <= 0.9613 (label-linear) or cost > label-mlp16, the approach fails.
```

```python
"""PCA + linear family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys, os

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('MKL_NUM_THREADS', '1')

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x5043414C  # 'PCAL'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def standardize(X, mean=None, std=None):
    if mean is None:
        mean = X.mean(axis=0)
    if std is None:
        std = X.std(axis=0)
        std[std == 0] = 1.0
    return (X - mean) / std, mean, std


def pca_fit(X_std, K):
    # X_std: n x d, centered and scaled
    # Return V (d x K) with top K principal components (columns)
    U, S, Vh = np.linalg.svd(X_std, full_matrices=False)
    # Vh rows are eigenvectors, top K rows correspond to largest singular values
    V = Vh[:K].T  # d x K
    return V


def project(X_std, V):
    # X_std: n x d, V: d x K -> n x K
    return X_std @ V


def train_logreg(Z, y, C, rng):
    n, K = Z.shape
    W = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            gW = z.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b


def evaluate(Z, y, W, b):
    scores = Z @ W + b
    preds = scores.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]

    # Split: last 20% for tuning
    n_tune = n // 5
    n_train = n - n_tune
    X_train, y_train = X[:n_train], y[:n_train]
    X_tune, y_tune = X[n_train:], y[n_train:]

    # Standardize on training portion
    X_train_std, mean, std = standardize(X_train.astype(np.float64))
    X_tune_std = (X_tune.astype(np.float64) - mean) / std

    rng = np.random.default_rng(SEED)

    # Try a range of K values
    K_candidates = [8, 12, 16, 20, 24, 28, 32, 36, 40, 48, 56]
    best_K = 16
    best_acc = -1.0
    for K in K_candidates:
        if K > d:
            continue
        V = pca_fit(X_train_std, K)
        Z_train = project(X_train_std, V)
        Z_tune = project(X_tune_std, V)
        W, b = train_logreg(Z_train, y_train, C, rng)
        acc = evaluate(Z_tune, y_tune, W, b)
        if acc > best_acc:
            best_acc = acc
            best_K = K

    # Retrain on full data with best_K
    X_full_std, mean_full, std_full = standardize(X.astype(np.float64))
    V_full = pca_fit(X_full_std, best_K)
    Z_full = project(X_full_std, V_full)
    W_full, b_full = train_logreg(Z_full, y, C, rng)

    # Prepare scaled components for inference: V_scaled = V_full * (1/std_full)
    inv_std = 1.0 / std_full
    V_scaled = (V_full * inv_std[:, None]).astype(np.float32)  # d x K
    mean_full = mean_full.astype(np.float32)

    # Pack weights.bin
    # Header: magic, d, K, C (4 int32)
    header = struct.pack("<4i", MAGIC, d, best_K, C)
    # mean[d], V_scaled[d*K], W[K*C], b[C]
    body = mean_full.tobytes() + V_scaled.tobytes() + W_full.astype(np.float32).tobytes() + b_full.astype(np.float32).tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* PCA + linear inference: ./infer weights.bin in.rec N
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    if (nw < 16 || hd[0] != 0x5043414C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d < 1 || K < 1 || K > d) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected_floats = (long)d + (long)d * K + (long)K * C + C;
    if (nw != 16 + 4L * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *V_scaled = mean + d;                     // d * K
    const float *W = V_scaled + (long)d * K;              // K * C
    const float *b = W + (long)K * C;                     // C

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * K);
    float *s = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Project: z = (x - mean) * V_scaled
        for (int kk = 0; kk < K; kk++) z[kk] = 0.0f;
        for (int j = 0; j < d; j++) {
            float diff = (float)xi[j] - mean[j];
            const float *vrow = V_scaled + (long)j * K;
            for (int kk = 0; kk < K; kk++) z[kk] += diff * vrow[kk];
        }

        // Scores: s = z * W + b
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int kk = 0; kk < K; kk++) {
            float zk = z[kk];
            const float *wrow = W + (long)kk * C;
            for (int c = 0; c < C; c++) s[c] += zk * wrow[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```