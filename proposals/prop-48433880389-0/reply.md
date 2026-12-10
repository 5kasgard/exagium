```hypothesis
Radial Basis Function Network (label-rbf) with k-means centers and ridge regression.
The 8x8 digit pixels have local structure; RBFs capture non-linearities with few centers (e.g., 20-100).
If dev accuracy ≤ 0.9613 (label-linear) or CPU cost exceeds label-linear, the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
GRID_K = [20, 50, 100]
GRID_SIGMA = [1.0, 2.0, 4.0]
GRID_LAMBDA = [1e-3, 1e-2, 1e-1]
KMEANS_ITER = 20

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans(X, K, rng):
    n, d = X.shape
    idx = rng.permutation(n)[:K]
    centers = X[idx].copy()
    for _ in range(KMEANS_ITER):
        # assign
        dists = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = dists.argmin(axis=1)
        # update
        new_centers = np.zeros_like(centers)
        counts = np.zeros(K, dtype=np.int64)
        for i in range(n):
            c = labels[i]
            new_centers[c] += X[i]
            counts[c] += 1
        for k in range(K):
            if counts[k] > 0:
                centers[k] = new_centers[k] / counts[k]
            else:
                # reinitialize empty cluster with a random point
                centers[k] = X[rng.integers(n)]
    return centers.astype(np.float32)

def rbf_features(X, centers, sigma):
    # X: (n, d), centers: (K, d) -> (n, K)
    n, d = X.shape
    K = centers.shape[0]
    phi = np.empty((n, K), dtype=np.float32)
    for i in range(n):
        diff = X[i] - centers  # (K, d) broadcasting
        dist2 = (diff * diff).sum(axis=1)
        phi[i] = np.exp(-dist2 / (2.0 * sigma * sigma))
    return phi

def train_ridge(phi, y, C, lam):
    # phi: (n, K), y: (n,) ints 0..C-1
    n, K = phi.shape
    # add bias column
    phi_b = np.hstack([phi, np.ones((n, 1), dtype=np.float32)])
    Y = np.zeros((n, C), dtype=np.float32)
    Y[np.arange(n), y] = 1.0
    # solve (phi_b^T phi_b + lam * I) W = phi_b^T Y
    A = phi_b.T @ phi_b
    A.flat[::K+2] += lam  # add lambda to diagonal (including bias? usually not, but we do for simplicity)
    B = phi_b.T @ Y
    W_full = np.linalg.solve(A, B)  # (K+1, C)
    W = W_full[:-1].astype(np.float32)  # (K, C)
    b = W_full[-1].astype(np.float32)   # (C,)
    return W, b

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]

    # split tuning (last 20%)
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_centers = None
    best_W = None
    best_b = None

    for K in GRID_K:
        centers = kmeans(X_train, K, rng)
        for sigma in GRID_SIGMA:
            phi_train = rbf_features(X_train, centers, sigma)
            for lam in GRID_LAMBDA:
                W, b = train_ridge(phi_train, y_train, C, lam)
                phi_tune = rbf_features(X_tune, centers, sigma)
                scores = phi_tune @ W + b
                pred = scores.argmax(axis=1)
                acc = (pred == y_tune).mean()
                if acc > best_acc:
                    best_acc = acc
                    best_params = (K, sigma, lam)
                    best_centers = centers.copy()
                    best_W = W.copy()
                    best_b = b.copy()

    # retrain on all data with best params
    K, sigma, lam = best_params
    centers = kmeans(X, K, rng)
    phi_all = rbf_features(X, centers, sigma)
    W, b = train_ridge(phi_all, y, C, lam)

    # write weights.bin
    # magic: 0x52424631 ('RBF1'), d, K, C, sigma, centers[K][d], W[K][C], b[C]
    magic = 0x52424631
    out = struct.pack("<4i f", magic, d, K, C, sigma)
    out += best_centers.astype("<f4").tobytes()
    out += best_W.astype("<f4").tobytes()
    out += best_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Radial Basis Function Network for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: one byte class index. */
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
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    float *ptr = (float *)(hd + 4);
    float sigma = *ptr++;
    float *centers = ptr; ptr += (long)K * d;
    float *W = ptr; ptr += (long)K * C;
    float *b = ptr;
    long expected = 20 + 4L * (1 + (long)K * d + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *phi = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // compute RBF features
        for (int c = 0; c < K; c++) {
            float dist2 = 0.0f;
            const float *cen = centers + (long)c * d;
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - cen[j];
                dist2 += diff * diff;
            }
            phi[c] = expf(-dist2 / (2.0f * sigma * sigma));
        }

        // compute scores
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int u = 0; u < K; u++) {
            float ph = phi[u];
            if (ph == 0.0f) continue;
            const float *wu = W + (long)u * C;
            for (int c = 0; c < C; c++) scores[c] += ph * wu[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```