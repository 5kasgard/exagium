```hypothesis
Family: label-rbf (RBF network with k-means centers and linear output). The 8x8 pixel counts have local correlations; RBF kernels capture non-linear boundaries better than linear models. With ~50 centers, it should beat linear accuracy while keeping inference fast (O(K*d) per item). If dev accuracy ≤ 96.13% or latency > 2× linear, the approach fails.
```

```python
"""RBF network for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Uses k-means centers on normalized ordinal features,
RBF features, then multinomial logistic regression via Adam. Hyperparameters (K, gamma)
chosen on last 20% tuning split, then retrained on all train."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 0.1, 1e-4, 64, 600000, 100
K_GRID = [30, 50, 70]
GAMMA_GRID = [0.005, 0.01, 0.02]
KM_ITERS = 10

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans(X, K, rng):
    n, d = X.shape
    idx = rng.choice(n, K, replace=False)
    centers = X[idx].copy()
    for _ in range(KM_ITERS):
        dists = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        assign = dists.argmin(axis=1)
        new_centers = np.zeros_like(centers)
        counts = np.zeros(K, dtype=np.int64)
        for i in range(n):
            c = assign[i]
            new_centers[c] += X[i]
            counts[c] += 1
        for k in range(K):
            if counts[k] > 0:
                centers[k] = new_centers[k] / counts[k]
            else:
                centers[k] = X[rng.integers(n)]
    return centers

def rbf_features(X, centers, gamma):
    n, d = X.shape
    K = centers.shape[0]
    phi = np.empty((n, K), dtype=np.float32)
    for k in range(K):
        diff = X - centers[k]
        dist2 = (diff * diff).sum(axis=1)
        phi[:, k] = np.exp(-gamma * dist2)
    return phi

def train_softmax(X, y, C, rng):
    n, D = X.shape
    W = (rng.uniform(-1, 1, (D, C)) * math.sqrt(6.0 / D)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x, yy = X[idx], y[idx]
            logits = x @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)
            gW = x.T @ grad + L2 * W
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

def accuracy(X, y, W, b):
    logits = X @ W + b
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_all.shape[1]
    n = X_all.shape[0]
    split = int(0.8 * n)
    rng = np.random.default_rng(SEED)

    best_acc = -1.0
    best_K = K_GRID[0]
    best_gamma = GAMMA_GRID[0]
    best_mean = None
    best_std = None
    best_centers = None
    best_W = None
    best_b = None

    for K in K_GRID:
        for gamma in GAMMA_GRID:
            X_tr = X_all[:split].astype(np.float64)
            y_tr = y_all[:split]
            X_val = X_all[split:].astype(np.float64)
            y_val = y_all[split:]

            mean = X_tr.mean(axis=0)
            std = X_tr.std(axis=0)
            std[std == 0] = 1.0
            X_tr_n = (X_tr - mean) / std
            X_val_n = (X_val - mean) / std

            centers = kmeans(X_tr_n, K, rng)
            phi_tr = rbf_features(X_tr_n.astype(np.float32), centers.astype(np.float32), gamma)
            phi_val = rbf_features(X_val_n.astype(np.float32), centers.astype(np.float32), gamma)

            phi_tr_b = np.hstack([phi_tr, np.ones((phi_tr.shape[0], 1), dtype=np.float32)])
            phi_val_b = np.hstack([phi_val, np.ones((phi_val.shape[0], 1), dtype=np.float32)])

            W, b = train_softmax(phi_tr_b, y_tr, C, np.random.default_rng(SEED))
            acc = accuracy(phi_val_b, y_val, W, b)
            if acc > best_acc:
                best_acc = acc
                best_K = K
                best_gamma = gamma
                best_mean = mean
                best_std = std
                best_centers = centers
                best_W = W
                best_b = b

    # Retrain on all data with best hyperparameters
    X_tr = X_all.astype(np.float64)
    y_tr = y_all
    mean = X_tr.mean(axis=0)
    std = X_tr.std(axis=0)
    std[std == 0] = 1.0
    X_tr_n = (X_tr - mean) / std
    centers = kmeans(X_tr_n, best_K, rng)
    phi_tr = rbf_features(X_tr_n.astype(np.float32), centers.astype(np.float32), best_gamma)
    phi_tr_b = np.hstack([phi_tr, np.ones((phi_tr.shape[0], 1), dtype=np.float32)])
    W, b = train_softmax(phi_tr_b, y_tr, C, np.random.default_rng(SEED))

    # Save weights
    magic = 0x52424631  # 'RBF1'
    K = best_K
    gamma = np.float32(best_gamma)
    mean_f = mean.astype(np.float32)
    std_f = std.astype(np.float32)
    centers_f = centers.astype(np.float32)
    W_f = W.astype(np.float32)
    b_f = b.astype(np.float32)

    expected = 16 + 4 + 4*d + 4*d + 4*K*d + 4*K*C + 4*C
    out = struct.pack("<5i f", magic, d, K, C, 0, gamma)  # placeholder for alignment
    # Actually pack step by step to avoid alignment issues
    out = struct.pack("<4i", magic, d, K, C)
    out += struct.pack("<f", gamma)
    out += mean_f.tobytes()
    out += std_f.tobytes()
    out += centers_f.tobytes()
    out += W_f.tobytes()
    out += b_f.tobytes()
    assert len(out) == expected, f"size mismatch {len(out)} vs {expected}"
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* RBF network inference: ./infer weights.bin in.rec N
 * Input record: d bytes (ordinal). Output: one byte class index. */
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
    float *ptr = (float *)(hd + 4);
    float gamma = *ptr++;
    float *mean = ptr; ptr += d;
    float *std = ptr; ptr += d;
    float *centers = ptr; ptr += (long)K * d;
    float *W = ptr; ptr += (long)K * C;
    float *b = ptr; ptr += C;
    long expected = 16 + 4 + 4L*d + 4L*d + 4L*K*d + 4L*K*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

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
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int u = 0; u < K; u++) {
                sum += rbf[u] * W[(long)u * C + c];
            }
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```