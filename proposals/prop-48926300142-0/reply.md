```hypothesis
Family: label-rbf (RBF network with k-means centers). Handwritten digits lie on a nonlinear manifold; RBF networks with centers placed by k-means on the training data capture local structure efficiently. With K=50 centers, inference requires ~50*64=3200 FLOPs per item, comparable to label-mlp16, and should exceed label-linear's 96.1% accuracy. Failure: if accuracy ≤ label-linear or instructions/item > 2×label-mlp16.
```

```python
"""label-rbf: RBF network with k-means centers for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin (deterministic: seed 1, single thread)
Ordinal features z-scored. K centers via k-means++ (seed 1). Gamma = 1/(2*median_pairwise_dist^2).
Softmax on RBF features with Adam (lr=3e-3, L2=1e-4, batch=64, epochs≤100).
Exports: magic 0x52424631, d, K, C; float32 mu[d], sd[d], centers[K][d], center_norm2[K], gamma, W[K][C], b[C]."""
import os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

import json, math, struct, sys

import numpy as np

K = 50
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans_plusplus(X, K, rng):
    n, d = X.shape
    centers = np.empty((K, d), dtype=np.float32)
    idx = rng.integers(n)
    centers[0] = X[idx]
    dist2 = np.sum((X - centers[0])**2, axis=1)
    for i in range(1, K):
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        centers[i] = X[idx]
        new_dist2 = np.sum((X - centers[i])**2, axis=1)
        dist2 = np.minimum(dist2, new_dist2)
    for _ in range(10):
        diff = X[:, None, :] - centers[None, :, :]
        dist2_all = np.sum(diff**2, axis=2)
        labels = np.argmin(dist2_all, axis=1)
        new_centers = np.zeros_like(centers)
        counts = np.zeros(K, dtype=np.int32)
        for j in range(n):
            c = labels[j]
            new_centers[c] += X[j]
            counts[c] += 1
        for k in range(K):
            if counts[k] > 0:
                centers[k] = new_centers[k] / counts[k]
            else:
                centers[k] = X[rng.integers(n)]
    return centers


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    rng = np.random.default_rng(SEED)

    X = X_bytes.astype(np.float64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd
    Z32 = Z.astype(np.float32)

    centers = kmeans_plusplus(Z32, K, rng)

    if K > 1:
        pdist2 = np.sum((centers[:, None, :] - centers[None, :, :])**2, axis=2)
        triu = pdist2[np.triu_indices(K, k=1)]
        median_dist2 = np.median(triu)
        gamma = 1.0 / (2.0 * median_dist2) if median_dist2 > 0 else 1.0
    else:
        gamma = 1.0
    gamma = np.float32(gamma)

    center_norm2 = np.sum(centers**2, axis=1).astype(np.float32)

    Z_norm2 = np.sum(Z32**2, axis=1)
    dots = Z32 @ centers.T
    dist2 = Z_norm2[:, None] - 2 * dots + center_norm2[None, :]
    Phi = np.exp(-gamma * dist2).astype(np.float32)

    n, k = Phi.shape
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(Phi_batch, y_batch):
        logits = Phi_batch @ W + b
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_batch)), y_batch] -= 1.0
        grad = probs / len(y_batch)
        gW = Phi_batch.T @ grad + L2 * W
        gb = grad.sum(axis=0)
        return gW.astype(np.float32), gb.astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            gW, gb = softmax_grad(Phi[idx], y[idx])
            t += 1
            for i, (p, gr) in enumerate(zip(params, [gW, gb])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", 0x52424631, d, K, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += centers.astype("<f4").tobytes()
    out += center_norm2.astype("<f4").tobytes()
    out += struct.pack("<f", gamma)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rbf: RBF network for label tasks. ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class index. */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x52424631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }

    float *ptr = (float *)(hd + 4);
    float *mu = ptr; ptr += d;
    float *sd = ptr; ptr += d;
    float *centers = ptr; ptr += (long)K * d;
    float *center_norm2 = ptr; ptr += K;
    float gamma = *ptr; ptr += 1;
    float *W = ptr; ptr += (long)K * C;
    float *b = ptr; ptr += C;

    long expected = 16 + 4L * (d + d + (long)K * d + K + 1 + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *phi = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float sum_z2 = 0.0f;
        for (int j = 0; j < d; j++) {
            float val = (float)xi[j];
            z[j] = (val - mu[j]) / sd[j];
            sum_z2 += z[j] * z[j];
        }

        for (int ci = 0; ci < K; ci++) {
            float dot = 0.0f;
            const float *c = centers + (long)ci * d;
            for (int j = 0; j < d; j++) dot += z[j] * c[j];
            float dist2 = sum_z2 - 2.0f * dot + center_norm2[ci];
            phi[ci] = expf(-gamma * dist2);
        }

        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int ci = 0; ci < K; ci++) {
            float ph = phi[ci];
            const float *w = W + (long)ci * C;
            for (int c = 0; c < C; c++) scores[c] += ph * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```