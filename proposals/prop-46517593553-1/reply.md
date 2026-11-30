```hypothesis
Family: label-rbf. Radial basis function network with k-means centers (K=32) and ridge-regression output weights. The 8x8 digit images have local stroke patterns; RBF kernels capture similarity to prototypes better than linear models. Deterministic k-means++ (seed 1) and closed-form solve ensure reproducibility. Expect dev accuracy > 0.9613 (label-linear) at ~10k Ir/item. Fails if accuracy ≤ 0.9613 or cost ≥ 50k Ir/item.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
K = 32
LAMBDA = 1e-4
MAX_KMEANS_ITER = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans(X, K, rng, max_iter=100):
    n, d = X.shape
    centers = np.empty((K, d), dtype=X.dtype)
    idx = rng.integers(n)
    centers[0] = X[idx]
    for i in range(1, K):
        dists = np.full(n, np.inf, dtype=X.dtype)
        for j in range(i):
            diff = X - centers[j]
            d2 = np.sum(diff * diff, axis=1)
            np.minimum(dists, d2, out=dists)
        total = dists.sum()
        if total == 0:
            idx = rng.integers(n)
        else:
            probs = dists / total
            idx = rng.choice(n, p=probs)
        centers[i] = X[idx]
    for _ in range(max_iter):
        labels = np.empty(n, dtype=np.int32)
        dists2 = np.empty((n, K), dtype=X.dtype)
        for k in range(K):
            diff = X - centers[k]
            dists2[:, k] = np.sum(diff * diff, axis=1)
        labels = np.argmin(dists2, axis=1)
        new_centers = np.zeros_like(centers)
        counts = np.zeros(K, dtype=np.int32)
        for j in range(n):
            c = labels[j]
            new_centers[c] += X[j]
            counts[c] += 1
        for k in range(K):
            if counts[k] > 0:
                new_centers[k] /= counts[k]
            else:
                new_centers[k] = X[rng.integers(n)]
        if np.allclose(centers, new_centers):
            centers = new_centers
            break
        centers = new_centers
    return centers, labels

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(X_bytes)
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(n, d)
    y = np.array([b[0] for b in y_bytes], dtype=np.int64)
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std = np.maximum(std, 1.0)
    Xz = (Xf - mean) / std
    rng = np.random.default_rng(SEED)
    centers, labels = kmeans(Xz, K, rng, MAX_KMEANS_ITER)
    dists2 = np.sum((Xz - centers[labels])**2, axis=1)
    median_dist = np.median(np.sqrt(dists2))
    gamma = 1.0 / (2.0 * median_dist * median_dist) if median_dist > 0 else 1.0
    dists2_all = np.empty((n, K), dtype=np.float64)
    for k in range(K):
        diff = Xz - centers[k]
        dists2_all[:, k] = np.sum(diff * diff, axis=1)
    Phi = np.exp(-gamma * dists2_all)
    Phi = np.hstack([np.ones((n, 1), dtype=np.float64), Phi])
    Y = np.zeros((n, C), dtype=np.float64)
    Y[np.arange(n), y] = 1.0
    A = Phi.T @ Phi + LAMBDA * np.eye(K + 1)
    B = Phi.T @ Y
    W = np.linalg.solve(A, B)
    center_norm2 = np.sum(centers * centers, axis=1)
    out = struct.pack("<4i", 0x52424631, d, K, C)
    out += struct.pack("<f", gamma)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += centers.astype("<f4").tobytes()
    out += center_norm2.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x52424631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    long expected = 16 + 4L * (1 + d + d + (long)K * d + K + (long)(K + 1) * C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *ptr = (float *)(hd + 4);
    float gamma = *ptr++;
    float *mean = ptr; ptr += d;
    float *std = ptr; ptr += d;
    float *centers = ptr; ptr += (long)K * d;
    float *center_norm2 = ptr; ptr += K;
    float *W = ptr;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xz = malloc(sizeof(float) * d);
    float *acts = malloc(sizeof(float) * (K + 1));
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float x_norm2 = 0.0f;
        for (int j = 0; j < d; j++) {
            float v = (float)xi[j];
            float z = (v - mean[j]) / std[j];
            xz[j] = z;
            x_norm2 += z * z;
        }
        acts[0] = 1.0f;
        for (int kk = 0; kk < K; kk++) {
            float dot = 0.0f;
            const float *c = centers + (long)kk * d;
            for (int j = 0; j < d; j++) dot += xz[j] * c[j];
            float dist2 = x_norm2 + center_norm2[kk] - 2.0f * dot;
            if (dist2 < 0) dist2 = 0;
            acts[kk + 1] = expf(-gamma * dist2);
        }
        for (int c = 0; c < C; c++) {
            float s = 0.0f;
            for (int kk = 0; kk <= K; kk++) s += acts[kk] * W[(long)kk * C + c];
            scores[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```