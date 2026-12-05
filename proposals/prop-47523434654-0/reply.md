```hypothesis
Propose label-rbf: a radial basis function network with one prototype per class (class centroids). The RBF layer computes Gaussian similarity to each centroid, followed by a linear classifier. This captures non-linear boundaries while keeping inference fast (only 10 centroids). If dev accuracy does not exceed label-linear (96.13%), the non-linearity is insufficient or centroids are poor representatives.
```

```python
"""label-rbf: RBF network with class centroids + linear output.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x52424631, d, K, C, gamma; float32 centroids[K][d], W_out[K][C], b_out[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
GAMMA_CANDIDATES = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_linear(X, y, C, epochs, rng):
    """Train linear softmax with Adam on features X (n, K). Returns W (K, C), b (C)."""
    n, K = X.shape
    W = np.zeros((K, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X[idx], y[idx]
            # softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def rbf_features(X, centroids, gamma):
    """X: (n, d), centroids: (K, d) -> (n, K)"""
    # squared Euclidean distance
    diff = X[:, None, :] - centroids[None, :, :]  # (n, K, d)
    dist2 = np.sum(diff * diff, axis=2)          # (n, K)
    return np.exp(-gamma * dist2).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    K = C  # one centroid per class

    # scale to [0,1]
    X = X.astype(np.float32) / 16.0

    n = X.shape[0]
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)

    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    rng = np.random.default_rng(SEED)

    # compute centroids on train split
    centroids = np.zeros((K, d), np.float32)
    for c in range(C):
        mask = (y_train == c)
        if np.any(mask):
            centroids[c] = X_train[mask].mean(axis=0)
        else:
            centroids[c] = X_train.mean(axis=0)

    best_gamma = GAMMA_CANDIDATES[0]
    best_acc = -1.0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(train_idx)))

    for gamma in GAMMA_CANDIDATES:
        Z_train = rbf_features(X_train, centroids, gamma)
        Z_tune = rbf_features(X_tune, centroids, gamma)
        W, b = train_linear(Z_train, y_train, C, epochs, rng)
        # evaluate
        S = Z_tune @ W + b
        pred = S.argmax(axis=1)
        acc = (pred == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_gamma = gamma

    # retrain on all data with best_gamma
    centroids_all = np.zeros((K, d), np.float32)
    for c in range(C):
        mask = (y == c)
        if np.any(mask):
            centroids_all[c] = X[mask].mean(axis=0)
        else:
            centroids_all[c] = X.mean(axis=0)

    Z_all = rbf_features(X, centroids_all, best_gamma)
    epochs_all = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W_out, b_out = train_linear(Z_all, y, C, epochs_all, rng)

    # write weights.bin
    magic = 0x52424631  # 'RBF1'
    out = struct.pack("<5i1f", magic, d, K, C, 0, best_gamma)  # extra int for alignment? Actually we need 4 ints + float.
    # Let's pack as: magic, d, K, C, gamma (float), then centroids, W_out, b_out.
    # We'll write magic, d, K, C as int32, gamma as float32.
    out = struct.pack("<4if", magic, d, K, C, best_gamma)
    out += centroids_all.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rbf inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixel counts 0..16). Output: one byte class index. */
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
    if (hd[0] != 0x52424631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    float gamma = *(float *)(hd + 4);
    if (C < 1 || C > 256 || K != C) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 + (size_t)K * d * 4 + (size_t)K * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *centroids = (const float *)(wb + 20);
    const float *W_out = centroids + (size_t)K * d;
    const float *b_out = W_out + (size_t)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *rbf = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);
    float *scaled = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // scale input to [0,1]
        for (int j = 0; j < d; j++) scaled[j] = xi[j] / 16.0f;
        // compute RBF features
        for (int c = 0; c < K; c++) {
            float dist2 = 0.0f;
            const float *cent = centroids + (size_t)c * d;
            for (int j = 0; j < d; j++) {
                float diff = scaled[j] - cent[j];
                dist2 += diff * diff;
            }
            rbf[c] = expf(-gamma * dist2);
        }
        // linear layer
        for (int c = 0; c < C; c++) scores[c] = b_out[c];
        for (int u = 0; u < K; u++) {
            float val = rbf[u];
            const float *wu = W_out + (size_t)u * C;
            for (int c = 0; c < C; c++) scores[c] += val * wu[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```