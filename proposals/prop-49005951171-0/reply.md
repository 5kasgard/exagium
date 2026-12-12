```hypothesis
Family: label-rbf (radial basis function network with k centers).
Why: RBF networks model non-linear boundaries well on low-dimensional image data like 8x8 digits.
A small number of centers (k≈10–20) keeps inference fast (∼2k flops/item) while capturing
pixel interactions that linear models miss. Hyperparameters (k, σ, λ) are tuned on the
last 20% of train.in. Failure: if dev accuracy ≤ label-linear (0.9613) at comparable or
higher instruction cost.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
# Hyperparameter grid for tuning
K_CHOICES = [5, 10, 15, 20, 30]
SIGMA_CHOICES = [0.1, 0.2, 0.5, 1.0]
L2_CHOICES = [1e-3, 1e-4, 1e-5]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans(X, k, seed=SEED, max_iter=30):
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), k, replace=False)
    centers = X[idx].copy()
    for _ in range(max_iter):
        diff = X[:, None, :] - centers[None, :, :]
        dist2 = (diff * diff).sum(axis=2)
        labels = dist2.argmin(axis=1)
        new_centers = np.zeros_like(centers)
        for j in range(k):
            mask = (labels == j)
            if mask.any():
                new_centers[j] = X[mask].mean(axis=0)
            else:
                new_centers[j] = centers[j]
        if np.allclose(centers, new_centers):
            break
        centers = new_centers
    return centers

def kernel_matrix(X, centers, sigma):
    # X: (n, d), centers: (k, d) -> (n, k)
    X2 = (X * X).sum(axis=1, keepdims=True)          # (n,1)
    C2 = (centers * centers).sum(axis=1, keepdims=True).T  # (1,k)
    XC = X @ centers.T                                # (n,k)
    dist2 = X2 - 2 * XC + C2
    np.maximum(dist2, 0, out=dist2)  # numerical safety
    return np.exp(-dist2 / (2 * sigma * sigma))

def solve_ridge(K, Y, l2):
    # K: (n, k), Y: (n, C) -> W: (k, C)
    A = K.T @ K + l2 * np.eye(K.shape[1])
    B = K.T @ Y
    return np.linalg.solve(A, B)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X_bytes.shape[0]

    # Scale to [0,1]
    X = X_bytes.astype(np.float64) / 16.0

    # Split: last 20% for tuning (file order)
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    # One-hot labels
    Y_tr = np.zeros((len(y_tr), C), dtype=np.float64)
    Y_tr[np.arange(len(y_tr)), y_tr] = 1.0
    Y_val = np.zeros((len(y_val), C), dtype=np.float64)
    Y_val[np.arange(len(y_val)), y_val] = 1.0

    best_acc = -1.0
    best_params = None
    best_centers = None
    best_W = None

    for k in K_CHOICES:
        centers = kmeans(X_tr, k)
        for sigma in SIGMA_CHOICES:
            K_tr = kernel_matrix(X_tr, centers, sigma)
            for l2 in L2_CHOICES:
                W = solve_ridge(K_tr, Y_tr, l2)
                K_val = kernel_matrix(X_val, centers, sigma)
                scores = K_val @ W
                preds = scores.argmax(axis=1)
                acc = (preds == y_val).mean()
                if acc > best_acc:
                    best_acc = acc
                    best_params = (k, sigma, l2)
                    best_centers = centers.copy()
                    best_W = W.copy()

    # Retrain on all data with best params
    k, sigma, l2 = best_params
    centers = kmeans(X, k)
    Y_all = np.zeros((n, C), dtype=np.float64)
    Y_all[np.arange(n), y] = 1.0
    K_all = kernel_matrix(X, centers, sigma)
    W = solve_ridge(K_all, Y_all, l2)

    # Write weights.bin: magic, d, k, C, sigma, centers (k*d), W (k*C)
    magic = 0x52424631  # 'RFB1'
    out = struct.pack("<5i f", magic, d, k, C, 0, sigma)  # 5 ints + float
    # The above packs 5 ints and a float, but we need to match infer.c reading.
    # Let's do: magic (int32), d (int32), k (int32), C (int32), sigma (float32)
    out = struct.pack("<4i f", magic, d, k, C, sigma)
    out += best_centers.astype(np.float32).tobytes()
    out += best_W.astype(np.float32).tobytes()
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
    int d = hd[1], k = hd[2], C = hd[3];
    float sigma = *(float *)(hd + 4);
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 + (size_t)k * d * 4 + (size_t)k * C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *centers = (const float *)(wb + 20);
    const float *W = centers + (size_t)k * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_vec = malloc(d * sizeof(float));
    float *kvals = malloc(k * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        for (int j = 0; j < d; j++) in_vec[j] = xi[j] / 16.0f;
        for (int j = 0; j < k; j++) {
            float dist2 = 0.0f;
            const float *c = centers + (size_t)j * d;
            for (int f = 0; f < d; f++) {
                float diff = in_vec[f] - c[f];
                dist2 += diff * diff;
            }
            kvals[j] = expf(-dist2 / (2.0f * sigma * sigma));
        }
        for (int c = 0; c < C; c++) scores[c] = 0.0f;
        for (int j = 0; j < k; j++) {
            float kv = kvals[j];
            const float *w = W + (size_t)j * C;
            for (int c = 0; c < C; c++) scores[c] += kv * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```