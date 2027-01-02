```hypothesis
Nyström kernel ridge regression with a degree-2 polynomial kernel and 100 k-means landmarks.  
The 8×8 pixel data has strong pairwise interactions that a polynomial kernel captures well;  
Nyström reduces the kernel matrix to 100 landmarks, giving O(100×64) inference instead of O(n_train).  
Fixed hyperparameters (m=100, λ=1.0) avoid tuning overhead. If dev accuracy is below 0.975 or  
inference cost exceeds 20k instructions/item, the approach is not competitive.
```

```python
import json, math, struct, sys

import numpy as np

MAGIC = 0x4E595331  # 'NYS1'
M = 100             # number of landmarks
LAMBDA = 1.0        # ridge regularization
KMEANS_ITERS = 10
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def polynomial_kernel(X, Y):
    """X: (n, d), Y: (m, d) uint8 -> (n, m) float32 kernel (x·y/16384 + 1)^2"""
    Xf = X.astype(np.float32) / 16.0          # scale to [0,1]
    Yf = Y.astype(np.float32) / 16.0
    dot = Xf @ Yf.T                            # (n, m) in [0, 64]
    dot = dot / 64.0 + 1.0                     # in [1, 2]
    return dot * dot                           # in [1, 4]

def kmeans(X, m, rng, iters=10):
    """X: (n, d) float32 in [0,1], return (m, d) centroids as uint8 (0..16)"""
    n = X.shape[0]
    idx = rng.choice(n, m, replace=False)
    cents = X[idx].copy()
    for _ in range(iters):
        # assign
        diff = X[:, None, :] - cents[None, :, :]   # (n, m, d)
        dist = np.sum(diff * diff, axis=2)         # (n, m)
        assign = np.argmin(dist, axis=1)           # (n,)
        # update
        new_cents = np.zeros_like(cents)
        counts = np.zeros(m, np.int32)
        np.add.at(new_cents, assign, X)
        np.add.at(counts, assign, 1)
        mask = counts > 0
        new_cents[mask] /= counts[mask, None]
        # keep old centroids for empty clusters
        new_cents[~mask] = cents[~mask]
        cents = new_cents
    return np.clip(np.round(cents * 16.0), 0, 16).astype(np.uint8)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # landmarks from k-means on normalized data
    X_norm = X.astype(np.float32) / 16.0
    landmarks = kmeans(X_norm, M, rng, KMEANS_ITERS)          # (M, d) uint8

    # kernel matrix between training points and landmarks
    Phi = polynomial_kernel(X, landmarks).astype(np.float32)   # (n, M)

    # one-hot labels
    Y = np.zeros((n, C), np.float32)
    Y[np.arange(n), y] = 1.0

    # solve (Phi^T Phi + λI) W = Phi^T Y  for W (M, C)
    G = Phi.T @ Phi                                            # (M, M)
    G.flat[::M+1] += LAMBDA
    P = Phi.T @ Y                                              # (M, C)
    W = np.linalg.solve(G, P).astype(np.float32)               # (M, C)

    # write weights.bin
    hdr = struct.pack("<4i", MAGIC, M, d, C)
    landmark_bytes = landmarks.tobytes()
    W_bytes = W.tobytes()
    open(sys.argv[4], "wb").write(hdr + landmark_bytes + W_bytes)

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
    if (nw < 16 || hd[0] != 0x4E595331) { fprintf(stderr, "bad weights\n"); return 3; }
    int M = hd[1], d = hd[2], C = hd[3];
    if (M <= 0 || d != 64 || C != 10) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16L + (long)M * d + (long)M * C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const unsigned char *landmarks = (const unsigned char *)(hd + 4);
    const float *W = (const float *)(landmarks + (long)M * d);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *phi = malloc(sizeof(float) * M);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // compute phi_j = (xi·landmark_j / 16384 + 1)^2
        for (int j = 0; j < M; j++) {
            const unsigned char *lj = landmarks + (long)j * d;
            int dot = 0;
            for (int p = 0; p < d; p++) dot += xi[p] * lj[p];
            float val = dot / 16384.0f + 1.0f;
            phi[j] = val * val;
        }

        // scores = phi^T W
        for (int c = 0; c < C; c++) scores[c] = 0.0f;
        for (int j = 0; j < M; j++) {
            float phij = phi[j];
            const float *wj = W + (long)j * C;
            for (int c = 0; c < C; c++) scores[c] += phij * wj[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```