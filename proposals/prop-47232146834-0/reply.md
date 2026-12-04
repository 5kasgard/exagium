```hypothesis
Propose label-rbf: an RBF network with k-means centers on standardized 8x8 pixels, followed by a linear layer.
The Gaussian kernel captures local pixel similarities (strokes, translations) that a linear model misses.
We tune K ∈ {50, 100, 150} on the last 20% of train.in; if dev accuracy ≤ 0.966 (≈0.5% above label-linear) the extra cost is not justified.
```

```python
"""label-rbf: RBF network with k-means centers + linear top layer.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
K_CHOICES = [50, 100, 150]
KMEANS_ITERS = 10
GAMMA = 0.05          # RBF width (1/(2*sigma^2))
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, K, rng, iters=KMEANS_ITERS):
    n, d = X.shape
    # k-means++ init
    centers = np.empty((K, d), dtype=np.float32)
    idx = rng.integers(n)
    centers[0] = X[idx]
    dist2 = np.full(n, np.inf, dtype=np.float32)
    for k in range(1, K):
        d2 = np.sum((X - centers[k-1])**2, axis=1)
        np.minimum(dist2, d2, out=dist2)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        centers[k] = X[idx]
    # Lloyd
    for _ in range(iters):
        diff = X[:, None, :] - centers[None, :, :]   # (n, K, d)
        d2 = np.sum(diff**2, axis=2)                 # (n, K)
        assign = np.argmin(d2, axis=1)
        new_centers = np.zeros_like(centers)
        counts = np.zeros(K, dtype=np.int32)
        for i in range(n):
            c = assign[i]
            new_centers[c] += X[i]
            counts[c] += 1
        for k in range(K):
            if counts[k]:
                centers[k] = new_centers[k] / counts[k]
            else:
                centers[k] = X[rng.integers(n)]
    return centers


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
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)
            gW = z.T @ grad + L2 * W
            gb = grad.sum(0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [gW, gb])):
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

    # split: last 20% for tuning
    n_all = len(X_all)
    n_tune = n_all // 5
    X_tr, X_tune = X_all[:-n_tune], X_all[-n_tune:]
    y_tr, y_tune = y_all[:-n_tune], y_all[-n_tune:]

    rng = np.random.default_rng(SEED)

    # standardize on training portion
    mu = X_tr.mean(axis=0).astype(np.float32)
    sd = X_tr.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_tr_std = ((X_tr - mu) / sd).astype(np.float32)
    X_tune_std = ((X_tune - mu) / sd).astype(np.float32)

    best_acc = -1.0
    best_K = K_CHOICES[0]
    best_centers = None
    best_W = None
    best_b = None

    for K in K_CHOICES:
        centers = kmeans(X_tr_std, K, rng)
        # RBF features
        def rbf_feats(X):
            diff = X[:, None, :] - centers[None, :, :]
            d2 = np.sum(diff**2, axis=2)
            return np.exp(-GAMMA * d2).astype(np.float32)
        Z_tr = rbf_feats(X_tr_std)
        Z_tune = rbf_feats(X_tune_std)
        W, b = train_linear(Z_tr, y_tr, C, rng)
        # evaluate
        scores = Z_tune @ W + b
        pred = scores.argmax(axis=1)
        acc = (pred == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_K = K
            best_centers = centers
            best_W = W
            best_b = b

    # retrain on all data with best_K
    mu_all = X_all.mean(axis=0).astype(np.float32)
    sd_all = X_all.std(axis=0).astype(np.float32)
    sd_all[sd_all == 0] = 1.0
    X_all_std = ((X_all - mu_all) / sd_all).astype(np.float32)
    centers = kmeans(X_all_std, best_K, rng)
    Z_all = np.exp(-GAMMA * np.sum((X_all_std[:, None, :] - centers[None, :, :])**2, axis=2)).astype(np.float32)
    W, b = train_linear(Z_all, y_all, C, rng)

    # write weights: magic, d, K, C, gamma, mean[d], std[d], centers[K][d], W[K][C], b[C]
    magic = 0x52424631  # "RBF1"
    out = struct.pack("<5i f", magic, d, best_K, C, 0, GAMMA)  # placeholder for gamma as float after 5 ints? Let's do proper.
    # Actually pack: 4 ints (magic, d, K, C) then float gamma, then arrays.
    out = struct.pack("<4i f", magic, d, best_K, C, GAMMA)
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
 * Input: 64-byte records (pixel counts 0..16). Output: one byte class 0..9.
 * Weights format: int32 magic=0x52424631, d, K, C; float gamma; float mean[d], std[d], centers[K][d], W[K][C], b[C]. */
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
    int32_t *hdi = (int32_t *)wb;
    if (nw < 20 || hdi[0] != 0x52424631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hdi[1], K = hdi[2], C = hdi[3];
    if (d != 64 || C != 10 || K <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    float *hdf = (float *)(hdi + 4);
    float gamma = hdf[0];
    float *mean = hdf + 1;
    float *std = mean + d;
    float *centers = std + d;
    float *W = centers + (long)K * d;
    float *b = W + (long)K * C;
    long expected = 20 + (1 + d + d + (long)K * d + (long)K * C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_std = malloc(d * sizeof(float));
    float *rbf = malloc(K * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // standardize
        for (int j = 0; j < d; j++) {
            x_std[j] = (xi[j] - mean[j]) / std[j];
        }
        // RBF features
        for (int c = 0; c < K; c++) {
            float sum = 0.0f;
            const float *center = centers + (long)c * d;
            for (int j = 0; j < d; j++) {
                float diff = x_std[j] - center[j];
                sum += diff * diff;
            }
            rbf[c] = expf(-gamma * sum);
        }
        // linear layer
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int u = 0; u < K; u++) {
            float val = rbf[u];
            const float *wu = W + (long)u * C;
            for (int c = 0; c < C; c++) scores[c] += val * wu[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```