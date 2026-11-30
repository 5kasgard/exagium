```hypothesis
Propose "label-rbf": an RBF network with centers randomly sampled from training data,
fixed-width Gaussian kernels, and ridge-regularized linear output. It should do well on
optdigits because the 64-dimensional pixel-count vectors are low-dimensional and locally
smooth, and RBF networks are classic strong performers on this dataset. If dev accuracy
does not exceed 0.965 (beating label-linear's 0.9613) or inference cost per item exceeds
label-linear's ~5000 Ir/item, the hypothesis fails.
```

```python
"""RBF network family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Hyperparameters chosen on last 20% of train.in (file order), then trained on all train.
Weights format: magic 0x52424631, d, K, C, gamma; float32 centers[K][d], weights[K][C], biases[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Hyperparameter grid for tuning split
K_GRID = [20, 50, 100]
GAMMA_GRID = [0.01, 0.1, 1.0]
LAMBDA_GRID = [1e-3, 1e-4, 1e-5]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sample_centers(X, K, rng):
    """Randomly sample K distinct rows from X as centers."""
    n = X.shape[0]
    idx = rng.choice(n, size=K, replace=False)
    return X[idx].copy()


def rbf_features(X, centers, gamma):
    """Compute RBF design matrix: exp(-gamma * ||x - c||^2)."""
    # X: (n, d), centers: (K, d)
    # Use broadcasting: (n, 1, d) - (1, K, d) -> (n, K, d)
    diff = X[:, None, :] - centers[None, :, :]  # (n, K, d)
    dist2 = np.sum(diff * diff, axis=2)         # (n, K)
    return np.exp(-gamma * dist2).astype(np.float32)


def train_ridge(Phi, Y, lam):
    """Solve (Phi^T Phi + lam I) W = Phi^T Y for W (K x C)."""
    K = Phi.shape[1]
    A = Phi.T @ Phi + lam * np.eye(K, dtype=np.float32)
    B = Phi.T @ Y
    W = np.linalg.solve(A, B)
    return W


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]

    # Normalize to [0,1] (pixel counts 0..16)
    X = X_bytes.astype(np.float32) / 16.0

    n = X.shape[0]
    # Tuning split: last 20% in file order
    split = int(0.8 * n)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    # One-hot labels
    Y_train = np.zeros((len(y_train), C), dtype=np.float32)
    Y_train[np.arange(len(y_train)), y_train] = 1.0
    Y_val = np.zeros((len(y_val), C), dtype=np.float32)
    Y_val[np.arange(len(y_val)), y_val] = 1.0

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_centers = None
    best_W = None
    best_bias = None

    # For each K, sample centers once from full training set (deterministic per K)
    centers_dict = {}
    for K in K_GRID:
        centers_dict[K] = sample_centers(X_train, K, np.random.default_rng(SEED + K))

    for K in K_GRID:
        centers = centers_dict[K]
        for gamma in GAMMA_GRID:
            Phi_train = rbf_features(X_train, centers, gamma)
            Phi_val = rbf_features(X_val, centers, gamma)
            for lam in LAMBDA_GRID:
                W = train_ridge(Phi_train, Y_train, lam)
                # Predict on validation
                scores_val = Phi_val @ W
                preds = np.argmax(scores_val, axis=1)
                acc = np.mean(preds == y_val)
                if acc > best_acc:
                    best_acc = acc
                    best_params = (K, gamma, lam)
                    best_centers = centers.copy()
                    best_W = W.copy()
                    # Bias is not used in this formulation (centers already allow offset), but we can add a bias term.
                    # For simplicity, we keep bias zero. Alternatively, we could add a constant feature.
                    # We'll add a bias by including a constant center? Not needed.
                    best_bias = np.zeros(C, dtype=np.float32)

    print(f"Best params: K={best_params[0]}, gamma={best_params[1]}, lambda={best_params[2]}, val_acc={best_acc:.4f}")

    # Retrain on full dataset with best hyperparameters
    K, gamma, lam = best_params
    # Resample centers from full X (deterministic)
    centers_full = sample_centers(X, K, np.random.default_rng(SEED + K))
    Phi_full = rbf_features(X, centers_full, gamma)
    Y_full = np.zeros((n, C), dtype=np.float32)
    Y_full[np.arange(n), y] = 1.0
    W_full = train_ridge(Phi_full, Y_full, lam)
    bias_full = np.zeros(C, dtype=np.float32)

    # Write weights.bin
    # Header: magic (uint32), d (int32), K (int32), C (int32), gamma (float32)
    header = struct.pack("<Iiiif", 0x52424631, d, K, C, gamma)
    # Centers: K * d float32 (row-major)
    centers_bytes = centers_full.astype("<f4").tobytes()
    # Weights: K * C float32 (row-major)
    weights_bytes = W_full.astype("<f4").tobytes()
    # Biases: C float32
    bias_bytes = bias_full.astype("<f4").tobytes()

    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(centers_bytes)
        f.write(weights_bytes)
        f.write(bias_bytes)


if __name__ == "__main__":
    main()
```

```c
/* RBF network inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (pixel counts 0..16). Output: one byte class index.
 * Weights format: magic 0x52424631, int32 d, K, C, float32 gamma,
 *   centers[K][d] (float32), weights[K][C] (float32), biases[C] (float32). */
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
    if (nw < 20) { fprintf(stderr, "bad weights: too small\n"); return 3; }

    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x52424631) { fprintf(stderr, "bad weights: magic mismatch\n"); return 3; }

    int32_t d = *(int32_t*)(wb + 4);
    int32_t K = *(int32_t*)(wb + 8);
    int32_t C = *(int32_t*)(wb + 12);
    float gamma = *(float*)(wb + 16);

    if (d <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights: invalid dimensions\n"); return 3; }

    // Expected size: header(20) + centers(K*d*4) + weights(K*C*4) + biases(C*4)
    long expected = 20 + (long)K * d * 4 + (long)K * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *centers = (const float*)(wb + 20);
    const float *weights = centers + (long)K * d;
    const float *biases = weights + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acts = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input to [0,1] (divide by 16)
        // Compute RBF activations
        for (int j = 0; j < K; j++) {
            float dist2 = 0.0f;
            const float *c = centers + (long)j * d;
            for (int f = 0; f < d; f++) {
                float diff = (xi[f] / 16.0f) - c[f];
                dist2 += diff * diff;
            }
            acts[j] = expf(-gamma * dist2);
        }

        // Linear combination
        for (int c = 0; c < C; c++) scores[c] = biases[c];
        for (int j = 0; j < K; j++) {
            float a = acts[j];
            const float *w = weights + (long)j * C;
            for (int c = 0; c < C; c++) scores[c] += a * w[c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(wb); if (x) free(x); free(acts); free(scores);
    return 0;
}
```