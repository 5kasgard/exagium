```hypothesis
Family: label-proto (multi-prototype nearest-centroid classifier). Optdigits pixels have clear spatial structure; a few prototypes per class capture non-linear boundaries that linear models miss. Inference is just C*K*d squared-distance adds (no multiplies in hot path), so it should beat label-linear accuracy at similar or lower Ir/item. Failure: if best dev accuracy <= 0.9613 or Ir/item >= 6000.
```
```python
"""label-proto: multi-prototype nearest-centroid classifier for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Tunes K (prototypes per class) on last 20% of train, then trains on all.
Weights format: magic(0x50524F54), d, K, C; then C*K*d float32 centroids (little-endian)."""
import json, math, struct, sys

import numpy as np

SEED = 1
K_CANDIDATES = (2, 3, 4, 5, 6, 8)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans_per_class(X, y, C, K, rng, max_iter=50):
    """Run k-means separately for each class; return centroids[C][K][d]."""
    n, d = X.shape
    cents = np.zeros((C, K, d), np.float32)
    for c in range(C):
        Xc = X[y == c]
        if len(Xc) == 0:
            cents[c] = rng.uniform(0, 16, (K, d)).astype(np.float32)
            continue
        if len(Xc) <= K:
            idx = rng.choice(len(Xc), K, replace=True)
            cents[c] = Xc[idx].astype(np.float32)
            continue
        # k-means++
        idx = [rng.integers(len(Xc))]
        for _ in range(1, K):
            dist2 = np.min(np.sum((Xc[:, None] - cents[c, idx])**2, axis=2), axis=1)
            prob = dist2 / dist2.sum()
            idx.append(rng.choice(len(Xc), p=prob))
        cents[c] = Xc[idx].astype(np.float32)
        for _ in range(max_iter):
            dist2 = np.sum((Xc[:, None] - cents[c])**2, axis=2)
            assign = np.argmin(dist2, axis=1)
            new_cents = np.zeros_like(cents[c])
            counts = np.zeros(K, np.int32)
            for i, a in enumerate(assign):
                new_cents[a] += Xc[i]
                counts[a] += 1
            for k in range(K):
                if counts[k] > 0:
                    new_cents[k] /= counts[k]
                else:
                    new_cents[k] = Xc[rng.integers(len(Xc))]
            if np.allclose(cents[c], new_cents):
                break
            cents[c] = new_cents
    return cents


def lvq_refine(X, y, cents, C, K, epochs=3, lr0=0.1, rng=None):
    """Learning Vector Quantization refinement."""
    if rng is None:
        rng = np.random.default_rng(SEED + 123)
    n, d = X.shape
    cents = cents.copy()
    for ep in range(epochs):
        lr = lr0 * (1 - ep / epochs)
        order = rng.permutation(n)
        for i in order:
            x = X[i].astype(np.float32)
            target = int(y[i])
            # find nearest centroid overall
            dist2 = np.sum((cents.reshape(-1, d) - x)**2, axis=1)
            win = int(np.argmin(dist2))
            win_c, win_k = divmod(win, K)
            if win_c == target:
                cents[win_c, win_k] += lr * (x - cents[win_c, win_k])
            else:
                cents[win_c, win_k] -= lr * (x - cents[win_c, win_k])
    return cents


def accuracy_on(X, y, cents, C, K):
    n, d = X.shape
    cents_flat = cents.reshape(C * K, d)
    correct = 0
    for i in range(n):
        dist2 = np.sum((cents_flat - X[i])**2, axis=1)
        pred = int(np.argmin(dist2) // K)
        if pred == y[i]:
            correct += 1
    return correct / n


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float32)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = len(X)

    # split: last 20% for tuning
    split = int(n * 0.8)
    X_tr, y_tr = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    rng = np.random.default_rng(SEED)

    # tune K
    best_K, best_acc = K_CANDIDATES[0], -1.0
    for K in K_CANDIDATES:
        cents = kmeans_per_class(X_tr, y_tr, C, K, rng)
        cents = lvq_refine(X_tr, y_tr, cents, C, K, rng=rng)
        acc = accuracy_on(X_tune, y_tune, cents, C, K)
        if acc > best_acc:
            best_acc, best_K = acc, K

    # retrain on all data with best K
    cents = kmeans_per_class(X, y, C, best_K, rng)
    cents = lvq_refine(X, y, cents, C, best_K, rng=rng)

    # pack weights
    magic = 0x50524F54  # "PROT"
    out = struct.pack("<4i", magic, d, best_K, C)
    out += cents.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-proto inference: ./infer weights.bin in.rec N
 * Input record: d bytes (uint8). Output record: 1 byte class index.
 * Weights: magic(0x50524F54), int32 d, K, C; then C*K*d float32 centroids (little-endian).
 * For each item, compute squared Euclidean distance to all centroids, pick class of nearest. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x50524F54) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (long)C * K * d;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *cents = (const float *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float best_dist = 1e30f; unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            for (int kk = 0; kk < K; kk++) {
                const float *cent = cents + ((long)c * K + kk) * d;
                float dist = 0.0f;
                for (int j = 0; j < d; j++) {
                    float diff = (float)xi[j] - cent[j];
                    dist += diff * diff;
                }
                if (dist < best_dist) {
                    best_dist = dist;
                    best_class = (unsigned char)c;
                }
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```