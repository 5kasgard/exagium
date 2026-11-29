```hypothesis
Family: label-rbf. A radial basis function network with k-means centers and a linear output layer.
Why: Optdigits pixels are ordinal 0..16; RBFs can model non-linear boundaries with few centers (K=64) while keeping inference fast (O(K*d) per item). The linear top layer is trained with the same deterministic Adam as label-linear.
Failure: If dev accuracy ≤ 0.9613 (label-linear) or inference cost > 2× label-linear.
```
```python
"""label-rbf: RBF network with k-means centers + linear output.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x52424631, d, K, C, gamma; float32 mean[d], std[d], centers[K][d], W[K][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
# Hyperparameter grid for tuning split (last 20% of train.in)
K_GRID = [32, 64, 128]
GAMMA_GRID = [0.01, 0.1, 1.0]
KMEANS_ITERS = 20


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, K, rng, iters=20):
    """Lloyd's algorithm, deterministic initialization."""
    n, d = X.shape
    # k-means++ style init with fixed seed
    centers = np.empty((K, d), np.float32)
    idx = rng.integers(n)
    centers[0] = X[idx]
    for k in range(1, K):
        dist2 = ((X[:, None, :] - centers[:k][None, :, :]) ** 2).sum(axis=2).min(axis=1)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        centers[k] = X[idx]
    for _ in range(iters):
        # assign
        dist2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        assign = dist2.argmin(axis=1)
        # update
        for k in range(K):
            mask = assign == k
            if mask.any():
                centers[k] = X[mask].mean(axis=0)
    return centers


def rbf_features(X, centers, gamma):
    """Compute exp(-gamma * ||x - c||^2) for each center."""
    # X: (n, d), centers: (K, d) -> (n, K)
    diff = X[:, None, :] - centers[None, :, :]   # (n, K, d)
    dist2 = (diff ** 2).sum(axis=2)              # (n, K)
    return np.exp(-gamma * dist2).astype(np.float32)


def train_linear(Z, y, C, rng):
    """Adam on softmax cross-entropy, returns W (K, C), b (C)."""
    n, K = Z.shape
    W = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # gradient
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)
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
    return params[0], params[1]


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n_all = X_all.shape[0]
    d = X_all.shape[1]

    # split: last 20% for tuning
    split = int(0.8 * n_all)
    X_tr, X_val = X_all[:split], X_all[split:]
    y_tr, y_val = y_all[:split], y_all[split:]

    rng = np.random.default_rng(SEED)

    # standardize on train split
    mu = X_tr.mean(axis=0).astype(np.float32)
    sd = X_tr.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_tr_s = (X_tr - mu) / sd
    X_val_s = (X_val - mu) / sd

    # grid search
    best_acc = -1.0
    best_K, best_gamma = K_GRID[0], GAMMA_GRID[0]
    best_centers = None
    for K in K_GRID:
        centers = kmeans(X_tr_s, K, rng, KMEANS_ITERS)
        for gamma in GAMMA_GRID:
            Z_tr = rbf_features(X_tr_s, centers, gamma)
            Z_val = rbf_features(X_val_s, centers, gamma)
            W, b = train_linear(Z_tr, y_tr, C, rng)
            logits = Z_val @ W + b
            pred = logits.argmax(axis=1)
            acc = (pred == y_val).mean()
            if acc > best_acc:
                best_acc = acc
                best_K, best_gamma = K, gamma
                best_centers = centers.copy()

    # retrain on all data with best hyperparameters
    mu_all = X_all.mean(axis=0).astype(np.float32)
    sd_all = X_all.std(axis=0).astype(np.float32)
    sd_all[sd_all == 0] = 1.0
    X_all_s = (X_all - mu_all) / sd_all
    centers = kmeans(X_all_s, best_K, rng, KMEANS_ITERS)
    Z_all = rbf_features(X_all_s, centers, best_gamma)
    W, b = train_linear(Z_all, y_all, C, rng)

    # pack weights
    # magic, d, K, C, gamma; mean[d], std[d], centers[K][d], W[K][C], b[C]
    magic = 0x52424631  # 'RBF1'
    out = struct.pack("<5i", magic, d, best_K, C, 0)  # gamma placeholder
    out = out[:-4] + struct.pack("<f", best_gamma)
    out += mu_all.astype("<f4").tobytes()
    out += sd_all.astype("<f4").tobytes()
    out += centers.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rbf inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: 1 byte class.
 * Weights: magic 0x52424631, d, K, C, gamma; float32 mean[d], std[d], centers[K][d], W[K][C], b[C]. */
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
    if (d <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    float gamma = *(float *)(hd + 4);
    float *mean = (float *)(hd + 5);
    float *std  = mean + d;
    float *centers = std + d;
    float *W = centers + (long)K * d;
    float *b = W + (long)K * C;
    long expected = 20 + (long)d * 4 * 2 + (long)K * d * 4 + (long)K * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_s = malloc(d * sizeof(float));
    float *rbf = malloc(K * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        /* standardize */
        for (int j = 0; j < d; j++) x_s[j] = (xi[j] - mean[j]) / std[j];
        /* RBF activations */
        for (int c = 0; c < K; c++) {
            float dist2 = 0.0f;
            const float *center = centers + (long)c * d;
            for (int j = 0; j < d; j++) {
                float diff = x_s[j] - center[j];
                dist2 += diff * diff;
            }
            rbf[c] = expf(-gamma * dist2);
        }
        /* linear output */
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int u = 0; u < K; u++) {
            float a = rbf[u];
            const float *wu = W + (long)u * C;
            for (int c = 0; c < C; c++) scores[c] += a * wu[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```