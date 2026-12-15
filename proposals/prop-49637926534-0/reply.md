```hypothesis
The label-rbf family uses a radial basis function network: k-means centers on z-scored pixels, Gaussian RBF features, and a linear output layer trained with Adam. It captures non-linear boundaries while keeping inference at O(K*d) per item (K=50, d=64). On optdigits, the spatial structure of digits should be well-modeled by RBFs. If dev accuracy does not exceed label-linear (0.9613) or inference cost exceeds label-mlp16 (8685 Ir/item), the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# hyperparameter grid for tuning
K_CHOICES = [30, 50, 80]
GAMMA_CHOICES = [0.1, 0.5, 1.0]
SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans(X, K, rng, max_iter=100):
    n, d = X.shape
    centroids = X[rng.choice(n, K, replace=False)]
    for _ in range(max_iter):
        dist2 = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        labels = dist2.argmin(axis=1)
        new_centroids = np.zeros_like(centroids)
        counts = np.zeros(K, dtype=np.int32)
        for i in range(n):
            c = labels[i]
            new_centroids[c] += X[i]
            counts[c] += 1
        for c in range(K):
            if counts[c] > 0:
                new_centroids[c] /= counts[c]
            else:
                new_centroids[c] = X[rng.integers(n)]
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids
    return centroids

def rbf_features(X, centers, gamma):
    # X: (n, d), centers: (K, d) -> (n, K)
    dist2 = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return np.exp(-gamma * dist2).astype(np.float32)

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
            grad = probs / len(yy)
            gW = z.T @ grad + L2 * W
            gb = grad.sum(axis=0)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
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
    rng = np.random.default_rng(SEED)

    # split: last 20% for tuning (file order)
    n = X.shape[0]
    n_tune = n // 5
    train_idx = slice(0, n - n_tune)
    tune_idx = slice(n - n_tune, n)

    # compute mean/std on training portion
    mean = X[train_idx].mean(axis=0).astype(np.float32)
    std = X[train_idx].std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    X_train = (X[train_idx].astype(np.float32) - mean) / std
    X_tune = (X[tune_idx].astype(np.float32) - mean) / std
    y_train = y[train_idx]
    y_tune = y[tune_idx]

    best_acc = -1
    best_K = K_CHOICES[0]
    best_gamma = GAMMA_CHOICES[0]
    best_centers = None
    best_W = None
    best_b = None

    for K in K_CHOICES:
        centers = kmeans(X_train, K, rng)
        for gamma in GAMMA_CHOICES:
            Z_train = rbf_features(X_train, centers, gamma)
            Z_tune = rbf_features(X_tune, centers, gamma)
            W, b = train_logreg(Z_train, y_train, C, rng)
            acc = evaluate(Z_tune, y_tune, W, b)
            if acc > best_acc:
                best_acc = acc
                best_K = K
                best_gamma = gamma
                best_centers = centers.copy()
                best_W = W.copy()
                best_b = b.copy()

    # retrain on all data with best hyperparameters
    mean_all = X.mean(axis=0).astype(np.float32)
    std_all = X.std(axis=0).astype(np.float32)
    std_all[std_all == 0] = 1.0
    X_all = (X.astype(np.float32) - mean_all) / std_all
    centers_all = kmeans(X_all, best_K, rng)
    Z_all = rbf_features(X_all, centers_all, best_gamma)
    W_all, b_all = train_logreg(Z_all, y, C, rng)

    # write weights.bin
    # magic 0x5242464C ('L','F','B','R' little-endian)
    magic = 0x5242464C
    header = struct.pack("<4i", magic, d, best_K, C)
    out = header
    out += mean_all.astype("<f4").tobytes()
    out += std_all.astype("<f4").tobytes()
    out += best_centers.astype("<f4").tobytes()
    out += struct.pack("<f", best_gamma)
    out += W_all.astype("<f4").tobytes()
    out += b_all.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x5242464C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }

    float *ptr = (float *)(hd + 4);
    float *mean = ptr; ptr += d;
    float *std = ptr; ptr += d;
    float *centers = ptr; ptr += (long)K * d;
    float gamma = *ptr; ptr++;
    float *W = ptr; ptr += (long)K * C;
    float *b = ptr; ptr += C;

    long expected = 16 + 4L * (2L * d + (long)K * d + 1 + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(sizeof(float) * d);
    float *rbf = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mean[j]) / std[j];
        }
        for (int c = 0; c < K; c++) {
            float dist2 = 0.0f;
            const float *cen = centers + (long)c * d;
            for (int j = 0; j < d; j++) {
                float diff = xnorm[j] - cen[j];
                dist2 += diff * diff;
            }
            rbf[c] = expf(-gamma * dist2);
        }
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int c = 0; c < K; c++) {
            float r = rbf[c];
            const float *w = W + (long)c * C;
            for (int j = 0; j < C; j++) scores[j] += r * w[j];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```