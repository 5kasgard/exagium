```hypothesis
Family: label-rbf. A radial basis function network: k-means centers (20-60) on pixel space, Gaussian kernels, softmax output. Non-linear decision boundaries suit handwritten digits; few centers keep inference fast (O(centers*64)). Fails if dev accuracy <= 0.9613 or instructions/item > 10000.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
N_CENTERS_GRID = [20, 30, 40, 50, 60]
GAMMA_GRID = [0.01, 0.1, 1.0, 10.0]
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, k, seed, max_iter=20):
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    idx = rng.choice(n, k, replace=False)
    centers = X[idx].copy()
    for _ in range(max_iter):
        diff = X[:, None, :] - centers[None, :, :]
        dist2 = (diff ** 2).sum(axis=2)
        labels = dist2.argmin(axis=1)
        new_centers = np.zeros_like(centers)
        counts = np.zeros(k, dtype=np.int32)
        for c in range(k):
            mask = (labels == c)
            if mask.any():
                new_centers[c] = X[mask].mean(axis=0)
                counts[c] = mask.sum()
        if np.allclose(centers, new_centers):
            break
        centers = new_centers
    return centers


def rbf_features(X, centers, gamma):
    diff = X[:, None, :] - centers[None, :, :]
    dist2 = (diff ** 2).sum(axis=2)
    return np.exp(-gamma * dist2).astype(np.float32)


def softmax_train(Z, y, C, epochs, batch, lr, l2, seed):
    n, k = Z.shape
    rng = np.random.default_rng(seed)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)
            grad_W = z.T @ grad_logits + l2 * W
            grad_b = grad_logits.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]
    split = int(0.8 * n)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]
    X_train_f = X_train.astype(np.float32)
    X_tune_f = X_tune.astype(np.float32)

    best_acc = -1.0
    best_n_centers = best_gamma = None
    best_centers = best_W = best_b = None

    for n_centers in N_CENTERS_GRID:
        for gamma in GAMMA_GRID:
            centers = kmeans(X_train_f, n_centers, SEED)
            Z_train = rbf_features(X_train_f, centers, gamma)
            Z_tune = rbf_features(X_tune_f, centers, gamma)
            epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / split))
            W, b = softmax_train(Z_train, y_train, C, epochs, BATCH, LR, L2, SEED)
            logits = Z_tune @ W + b
            preds = logits.argmax(axis=1)
            acc = (preds == y_tune).mean()
            if acc > best_acc:
                best_acc = acc
                best_n_centers, best_gamma = n_centers, gamma
                best_centers, best_W, best_b = centers, W, b

    # retrain on full data
    X_full_f = X.astype(np.float32)
    centers = kmeans(X_full_f, best_n_centers, SEED)
    Z_full = rbf_features(X_full_f, centers, best_gamma)
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    W, b = softmax_train(Z_full, y, C, epochs, BATCH, LR, L2, SEED)

    magic = 0x52424631  # 'RBF1'
    out = struct.pack("<4i", magic, d, best_n_centers, C)
    out += struct.pack("<f", best_gamma)
    out += centers.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x52424631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], n_centers = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    float *ptr = (float *)(hd + 4);
    float gamma = ptr[0];
    float *centers = ptr + 1;
    float *W = centers + (long)n_centers * d;
    float *b = W + (long)n_centers * C;
    long expected = 16 + 4 + 4L * (1 + (long)n_centers * d + (long)n_centers * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *phi = malloc(sizeof(float) * n_centers);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < n_centers; c++) {
            float dist2 = 0.0f;
            const float *center = centers + (long)c * d;
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - center[j];
                dist2 += diff * diff;
            }
            phi[c] = expf(-gamma * dist2);
        }
        for (int cls = 0; cls < C; cls++) {
            float sum = b[cls];
            for (int c = 0; c < n_centers; c++) {
                sum += phi[c] * W[(long)c * C + cls];
            }
            scores[cls] = sum;
        }
        unsigned char best = 0;
        for (int cls = 1; cls < C; cls++) {
            if (scores[cls] > scores[best]) best = (unsigned char)cls;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```