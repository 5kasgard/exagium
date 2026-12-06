```hypothesis
Family: label-rbf (Radial Basis Function network with k-means centers and linear output).
Why: Optdigits has non-linear class boundaries; RBF networks capture this with few centers. Distance computations are cache-friendly and avoid hidden-layer matmuls, offering a speed/accuracy trade-off between label-linear and label-mlp16. Tuning K and gamma on the validation split should beat 0.9613 accuracy.
Failure: If dev accuracy ≤ 0.9613 or instructions/item exceed label-mlp16 (8685), the model does not meet the goal.
```

```python
"""label-rbf: RBF network with k-means centers and linear output.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weight format: magic 0x52424631, d, K, C, gamma; float32 mean[d], std[d], centers[K][d], W[K][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
# Hyperparameter grid for tuning split
K_GRID = [10, 20, 30, 40, 50]
GAMMA_GRID = [0.1, 0.5, 1.0, 2.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, K, rng, max_iter=50):
    n, d = X.shape
    # k-means++ initialization
    centers = np.empty((K, d), dtype=np.float32)
    idx = rng.integers(n)
    centers[0] = X[idx]
    for k in range(1, K):
        dist2 = np.min(np.sum((X[:, None] - centers[:k]) ** 2, axis=2), axis=1)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        centers[k] = X[idx]
    # Lloyd iterations
    for _ in range(max_iter):
        dist2 = np.sum((X[:, None] - centers) ** 2, axis=2)
        assign = np.argmin(dist2, axis=1)
        new_centers = np.zeros_like(centers)
        counts = np.zeros(K, dtype=np.int32)
        for i in range(n):
            new_centers[assign[i]] += X[i]
            counts[assign[i]] += 1
        for k in range(K):
            if counts[k]:
                new_centers[k] /= counts[k]
            else:
                # reassign empty cluster to a random point
                new_centers[k] = X[rng.integers(n)]
        if np.allclose(centers, new_centers):
            break
        centers = new_centers
    return centers.astype(np.float32)


def rbf_features(X, centers, gamma):
    # X: (n, d), centers: (K, d) -> (n, K)
    diff = X[:, None, :] - centers[None, :, :]  # (n, K, d)
    dist2 = np.sum(diff * diff, axis=2)
    return np.exp(-gamma * dist2).astype(np.float32)


def train_linear(Z, y, C, rng):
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
            # softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_all.shape[1]
    rng = np.random.default_rng(SEED)

    # Split: last 20% for tuning
    n = len(X_all)
    split = int(0.8 * n)
    X_train, y_train = X_all[:split], y_all[:split]
    X_tune, y_tune = X_all[split:], y_all[split:]

    # Encode: all features are ordinal -> z-score on training portion
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    def encode(X):
        return ((X.astype(np.float32) - mean) / std).astype(np.float32)

    X_train_enc = encode(X_train)
    X_tune_enc = encode(X_tune)

    # Hyperparameter search on tuning split
    best_acc, best_K, best_gamma = -1, K_GRID[0], GAMMA_GRID[0]
    for K in K_GRID:
        centers = kmeans(X_train_enc, K, rng)
        for gamma in GAMMA_GRID:
            Z_train = rbf_features(X_train_enc, centers, gamma)
            Z_tune = rbf_features(X_tune_enc, centers, gamma)
            W, b = train_linear(Z_train, y_train, C, rng)
            # evaluate
            scores = Z_tune @ W + b
            pred = np.argmax(scores, axis=1)
            acc = (pred == y_tune).mean()
            if acc > best_acc:
                best_acc, best_K, best_gamma = acc, K, gamma

    # Retrain on all data with best hyperparameters
    mean_all = X_all.mean(axis=0).astype(np.float32)
    std_all = X_all.std(axis=0).astype(np.float32)
    std_all[std_all == 0] = 1.0
    X_all_enc = ((X_all.astype(np.float32) - mean_all) / std_all).astype(np.float32)
    centers = kmeans(X_all_enc, best_K, rng)
    Z_all = rbf_features(X_all_enc, centers, best_gamma)
    W, b = train_linear(Z_all, y_all, C, rng)

    # Write weights
    magic = 0x52424631  # 'RBF1'
    header = struct.pack("<4if", magic, d, best_K, C, best_gamma)
    out = header
    out += mean_all.astype("<f4").tobytes()
    out += std_all.astype("<f4").tobytes()
    out += centers.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rbf inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: one byte class index.
 * Weight format: magic 0x52424631, d, K, C, gamma; float32 mean[d], std[d], centers[K][d], W[K][C], b[C]. */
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x52424631) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    float gamma = *(float *)(hd + 4);
    if (d <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    float *mean = (float *)(hd + 5);
    float *std = mean + d;
    float *centers = std + d;
    float *W = centers + (long)K * d;
    float *b = W + (long)K * C;
    long expected = 20 + 4L * (d + d + (long)K * d + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *enc = malloc(sizeof(float) * d);
    float *rbf = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // encode
        for (int j = 0; j < d; j++) enc[j] = (xi[j] - mean[j]) / std[j];
        // RBF features
        for (int c = 0; c < K; c++) {
            float sum = 0.0f;
            const float *cen = centers + (long)c * d;
            for (int j = 0; j < d; j++) {
                float diff = enc[j] - cen[j];
                sum += diff * diff;
            }
            rbf[c] = expf(-gamma * sum);
        }
        // linear layer
        for (int cl = 0; cl < C; cl++) scores[cl] = b[cl];
        for (int c = 0; c < K; c++) {
            float rc = rbf[c];
            const float *w = W + (long)c * C;
            for (int cl = 0; cl < C; cl++) scores[cl] += rc * w[cl];
        }
        // argmax
        unsigned char best = 0;
        for (int cl = 1; cl < C; cl++) if (scores[cl] > scores[best]) best = (unsigned char)cl;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```