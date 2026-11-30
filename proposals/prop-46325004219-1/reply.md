```hypothesis
Family: label-proto (prototype-based classifier with per-class k-means centroids).
Why: 8x8 digit classes have non-linear boundaries; a small set of prototypes per class captures
  intra-class variation better than a single linear separator. Inference is fast: precomputed
  squared-distance tables (K*d*256 float32) allow O(K*d) lookup per item with no exponentials.
Failure signal: dev accuracy <= 0.9613 (label-linear) or Ir/item > 10000 (slower than mlp16).
```
```python
import json, struct, sys
import numpy as np

SEED = 1
PROTOS_PER_CLASS_CANDIDATES = [5, 8, 10, 12, 15]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans(X, k, rng, max_iter=100):
    n, d = X.shape
    centroids = np.zeros((k, d), dtype=X.dtype)
    idx = rng.integers(n)
    centroids[0] = X[idx]
    for i in range(1, k):
        dists = np.min(np.sum((X[:, None, :] - centroids[:i])**2, axis=2), axis=1)
        probs = dists / dists.sum()
        idx = rng.choice(n, p=probs)
        centroids[i] = X[idx]
    for _ in range(max_iter):
        dists = np.sum((X[:, None, :] - centroids)**2, axis=2)
        labels = np.argmin(dists, axis=1)
        new_centroids = np.zeros_like(centroids)
        counts = np.zeros(k, dtype=int)
        for i in range(n):
            c = labels[i]
            new_centroids[c] += X[i]
            counts[c] += 1
        for j in range(k):
            if counts[j] > 0:
                new_centroids[j] = (new_centroids[j] // counts[j]).astype(np.uint8)
            else:
                new_centroids[j] = X[rng.integers(n)]
        if np.array_equal(centroids, new_centroids):
            break
        centroids = new_centroids
    return centroids

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_all.shape
    C = card["classes"]
    split = int(n * 0.8)
    X_train, X_val = X_all[:split], X_all[split:]
    y_train, y_val = y_all[:split], y_all[split:]
    rng = np.random.default_rng(SEED)
    best_M, best_acc = PROTOS_PER_CLASS_CANDIDATES[0], -1.0
    for M in PROTOS_PER_CLASS_CANDIDATES:
        K = M * C
        protos = np.zeros((K, d), dtype=np.uint8)
        plabels = np.zeros(K, dtype=np.uint8)
        for c in range(C):
            Xc = X_train[y_train == c]
            if len(Xc) == 0:
                Xc = X_train
            centroids = kmeans(Xc, M, rng)
            protos[c*M:(c+1)*M] = centroids
            plabels[c*M:(c+1)*M] = c
        tables = np.zeros((K, d, 256), dtype=np.float32)
        for k in range(K):
            for j in range(d):
                diff = np.arange(256, dtype=np.float32) - protos[k, j]
                tables[k, j] = diff * diff
        correct = 0
        for i in range(len(X_val)):
            x = X_val[i]
            dists = np.sum(tables[np.arange(K), np.arange(d)[:, None], x], axis=1)
            pred = plabels[np.argmin(dists)]
            if pred == y_val[i]:
                correct += 1
        acc = correct / len(X_val)
        if acc > best_acc:
            best_acc, best_M = acc, M
    M = best_M
    K = M * C
    protos = np.zeros((K, d), dtype=np.uint8)
    plabels = np.zeros(K, dtype=np.uint8)
    rng = np.random.default_rng(SEED)
    for c in range(C):
        Xc = X_all[y_all == c]
        if len(Xc) == 0:
            Xc = X_all
        centroids = kmeans(Xc, M, rng)
        protos[c*M:(c+1)*M] = centroids
        plabels[c*M:(c+1)*M] = c
    tables = np.zeros((K, d, 256), dtype=np.float32)
    for k in range(K):
        for j in range(d):
            diff = np.arange(256, dtype=np.float32) - protos[k, j]
            tables[k, j] = diff * diff
    magic = 0x544F5250  # 'PROT' little-endian
    out = struct.pack("<4i", magic, d, K, C)
    out += protos.tobytes()
    out += plabels.tobytes()
    out += tables.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16 || hd[0] != 0x544F5250) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || K <= 0 || C != 10) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 16L + (long)K * d + K + (long)K * d * 256 * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    unsigned char *protos = wb + 16;
    unsigned char *plabels = protos + (long)K * d;
    float *tables = (float *)(plabels + K);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *dists = malloc(sizeof(float) * K);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int p = 0; p < K; p++) {
            float sum = 0.0f;
            const float *tp = tables + (long)p * d * 256;
            for (int j = 0; j < d; j++) sum += tp[(long)j * 256 + xi[j]];
            dists[p] = sum;
        }
        int best_p = 0;
        for (int p = 1; p < K; p++) if (dists[p] < dists[best_p]) best_p = p;
        unsigned char pred = plabels[best_p];
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```