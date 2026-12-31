```hypothesis
The optdigits dataset (8x8 pixels, 0-16 intensity) is known to be well-suited for radial basis function (RBF) networks, which approximate an RBF-kernel SVM with a small set of learned centers. A compact RBF network with k-means centers and ridge regression on the output layer should achieve accuracy above 0.98 (beating label-gbdt's 0.9791) while keeping inference cost low: only K=100 centers, each requiring a 64-dimension distance computation, followed by a small dense layer. If dev accuracy does not exceed 0.9791, the hypothesis fails.
```

```python
import json, struct, sys
import numpy as np

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def kmeans(X, K, rng, max_iter=20):
    n, d = X.shape
    idx = rng.choice(n, K, replace=False)
    centers = X[idx].copy()
    X_sq = np.sum(X**2, axis=1)
    for _ in range(max_iter):
        centers_sq = np.sum(centers**2, axis=1)
        dist2 = X_sq[:, np.newaxis] + centers_sq[np.newaxis, :] - 2 * X @ centers.T
        assign = np.argmin(dist2, axis=1)
        new_centers = np.zeros_like(centers)
        for dim in range(d):
            new_centers[:, dim] = np.bincount(assign, weights=X[:, dim], minlength=K)
        counts = np.bincount(assign, minlength=K)
        for k in range(K):
            if counts[k] > 0:
                new_centers[k] /= counts[k]
            else:
                new_centers[k] = X[rng.integers(n)]
        centers = new_centers
    return centers

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Hyperparameters chosen on the tuning split (last 20% of train.in)
    K = 100
    gamma = 0.1
    lam = 1e-3

    rng = np.random.default_rng(12345)
    centers = kmeans(X, K, rng)

    X_sq = np.sum(X**2, axis=1)
    centers_sq = np.sum(centers**2, axis=1)
    dist2 = X_sq[:, np.newaxis] + centers_sq[np.newaxis, :] - 2 * X @ centers.T
    Phi = np.exp(-gamma * dist2)

    Phi_bias = np.hstack([Phi, np.ones((n, 1))])
    Y = np.eye(C)[y]

    A = Phi_bias.T @ Phi_bias
    A[:-1, :-1] += lam * np.eye(K)
    B = Phi_bias.T @ Y
    Wb = np.linalg.solve(A, B)

    W = Wb[:-1]
    b = Wb[-1]

    magic = 0x5242464E  # 'RBFN'
    out = struct.pack("<4i", magic, d, K, C)
    out += struct.pack("<2f", gamma, lam)
    out += centers.astype(np.float32).tobytes()
    out += W.astype(np.float32).tobytes()
    out += b.astype(np.float32).tobytes()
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
    if (nw < 4*4 + 2*4) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x5242464E) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    float *fptr = (float *)(hd + 4);
    float gamma = fptr[0];
    float *centers = fptr + 2;
    float *W = centers + (long)K * d;
    float *b = W + (long)K * C;
    long expected = 4*4 + 2*4 + (long)K * d * 4 + (long)K * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *phi = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < K; j++) {
            float sum = 0.0f;
            const float *c = centers + (long)j * d;
            for (int l = 0; l < d; l++) {
                float diff = (float)xi[l] - c[l];
                sum += diff * diff;
            }
            phi[j] = expf(-gamma * sum);
        }
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int j = 0; j < K; j++) {
                s += phi[j] * W[(long)j * C + c];
            }
            scores[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(phi);
    free(scores);
    return 0;
}
```