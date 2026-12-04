```hypothesis
Prototype-based classifier (label-proto) learning K centroids per class via k-means.
On optdigits, 8x8 digits form tight clusters; multiple prototypes capture non-linear boundaries
better than a single linear separator. It should exceed label-linear's 0.9613 dev accuracy
while being much faster than k-NN. If dev accuracy ≤0.9613, the family fails to improve.
```
```python
"""label-proto: prototype classifier with k-means per class.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, struct, sys
import numpy as np

SEED = 1
K_CANDIDATES = list(range(1, 11))  # 1..10 prototypes per class
MAX_ITER = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans(X, K, seed):
    """X: (n, d) float32, returns (K, d) float32 centroids."""
    rng = np.random.default_rng(seed)
    n, d = X.shape
    # initialize with K distinct random samples
    idx = rng.choice(n, K, replace=False)
    cents = X[idx].copy()
    for _ in range(MAX_ITER):
        # distances (n, K)
        diff = X[:, None, :] - cents[None, :, :]
        dist = np.sum(diff * diff, axis=2)
        assign = np.argmin(dist, axis=1)
        new_cents = np.zeros_like(cents)
        counts = np.zeros(K, dtype=np.int32)
        for i in range(n):
            c = assign[i]
            new_cents[c] += X[i]
            counts[c] += 1
        for c in range(K):
            if counts[c] == 0:
                # reinitialize empty cluster to a random point
                new_cents[c] = X[rng.integers(n)]
            else:
                new_cents[c] /= counts[c]
        if np.allclose(cents, new_cents):
            cents = new_cents
            break
        cents = new_cents
    return cents.astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # tuning split: last 20% in file order
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    best_K, best_acc = 1, -1.0
    for K in K_CANDIDATES:
        # train on train_idx
        all_cents = []
        for c in range(C):
            Xc = X_train[y_train == c].astype(np.float32)
            if len(Xc) == 0:
                cents = np.zeros((K, d), np.float32)
            else:
                cents = kmeans(Xc, K, seed=12345 + K)
            all_cents.append(cents)
        cents = np.vstack(all_cents)  # (C*K, d)
        # evaluate on tune_idx
        Xt = X_tune.astype(np.float32)
        # compute squared norms of centroids
        cents_norm = np.sum(cents * cents, axis=1)
        # distances: ||x||^2 - 2<x,c> + ||c||^2, ignore ||x||^2
        scores = -2 * Xt @ cents.T + cents_norm  # (n_tune, C*K)
        pred_idx = np.argmin(scores, axis=1)
        pred = pred_idx // K
        acc = np.mean(pred == y_tune)
        if acc > best_acc or (acc == best_acc and K < best_K):
            best_acc, best_K = acc, K

    # final training on all data with best_K
    all_cents = []
    for c in range(C):
        Xc = X[y == c].astype(np.float32)
        if len(Xc) == 0:
            cents = np.zeros((best_K, d), np.float32)
        else:
            cents = kmeans(Xc, best_K, seed=12345 + best_K)
        all_cents.append(cents)
    cents = np.vstack(all_cents)  # (C*best_K, d)

    # write weights.bin
    # magic 0x544F5250 ('PROT' little-endian), d, C, K
    header = struct.pack("<4I", 0x544F5250, d, C, best_K)
    body = cents.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-proto inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class index. */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x544F5250) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3];
    if (C < 1 || C > 256 || K < 1 || d != 64) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L * (long)C * K * d;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *cents = (const float *)(hd + 4);
    int PK = C * K;
    // precompute squared norms of centroids
    float *cents_norm = malloc(PK * sizeof(float));
    for (int i = 0; i < PK; i++) {
        float sum = 0.0f;
        const float *p = cents + (long)i * d;
        for (int j = 0; j < d; j++) sum += p[j] * p[j];
        cents_norm[i] = sum;
    }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xbuf = malloc(d * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xbuf[j] = (float)xi[j];
        float best_score = 1e30f; int best_idx = 0;
        for (int p = 0; p < PK; p++) {
            const float *cp = cents + (long)p * d;
            float dot = 0.0f;
            for (int j = 0; j < d; j++) dot += xbuf[j] * cp[j];
            float score = -2.0f * dot + cents_norm[p];
            if (score < best_score) { best_score = score; best_idx = p; }
        }
        unsigned char cls = (unsigned char)(best_idx / K);
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```