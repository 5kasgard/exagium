```hypothesis
Family: label-rbfkm (RBF network with k-means centers + ridge regression output).
Why: The 8x8 digit images have spatial structure; RBF kernels capture non-linearities well. K-means centers adapt to data density (unlike random Fourier features). Ridge regression on the RBF features gives strong generalization with a closed-form solution (deterministic, fast). Inference costs ~m*d distance ops + m*C multiply-adds; with m=50 this is ~10k ops, competitive with label-gbdt's 41k.
Failure: Dev accuracy < 0.975 or instructions/item > 50000 would show it doesn't beat label-gbdt (0.9791, 41743).
```
```python
import json, math, struct, sys

import numpy as np

SEED = 12345
M_VALUES = [20, 30, 50, 80, 100]
GAMMA_VALUES = [0.1, 0.5, 1.0, 2.0, 5.0]
LAMBDA_VALUES = [1e-4, 1e-3, 1e-2, 1e-1]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, m, rng, max_iter=100):
    n, d = X.shape
    centroids = np.zeros((m, d), dtype=X.dtype)
    idx = rng.integers(n)
    centroids[0] = X[idx]
    for i in range(1, m):
        diffs = X[:, None] - centroids[None, :i]
        dists = np.min(np.sum(diffs * diffs, axis=2), axis=1)
        probs = dists / dists.sum()
        idx = rng.choice(n, p=probs)
        centroids[i] = X[idx]
    for _ in range(max_iter):
        diffs = X[:, None] - centroids[None]
        dists = np.sum(diffs * diffs, axis=2)
        labels = np.argmin(dists, axis=1)
        new_centroids = np.zeros_like(centroids)
        counts = np.zeros(m, dtype=np.int32)
        for j in range(n):
            c = labels[j]
            new_centroids[c] += X[j]
            counts[c] += 1
        for i in range(m):
            if counts[i] > 0:
                new_centroids[i] /= counts[i]
            else:
                idx = rng.integers(n)
                new_centroids[i] = X[idx]
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids
    return centroids


def rbf_kernel(X, centers, gamma):
    X_norm = np.sum(X * X, axis=1, keepdims=True)
    C_norm = np.sum(centers * centers, axis=1, keepdims=True).T
    XC = X @ centers.T
    dists = X_norm + C_norm - 2.0 * XC
    np.maximum(dists, 0.0, out=dists)
    return np.exp(-gamma * dists, dtype=np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_raw = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    n, d = X_raw.shape
    C = card["classes"]

    X = X_raw.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std

    n_tune = n // 5
    n_train = n - n_tune
    X_train, X_tune = X[:n_train], X[n_train:]
    y_train, y_tune = y_raw[:n_train], y_raw[n_train:]

    Y_train = np.eye(C, dtype=np.float32)[y_train]
    Y_tune = np.eye(C, dtype=np.float32)[y_tune]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_m = best_gamma = best_lam = None
    best_centers = None
    best_W = None

    for m in M_VALUES:
        centers = kmeans(X_train, m, rng)
        for gamma in GAMMA_VALUES:
            Phi_train = rbf_kernel(X_train, centers, gamma)
            Phi_tune = rbf_kernel(X_tune, centers, gamma)
            PhiT_Phi = Phi_train.T @ Phi_train
            for lam in LAMBDA_VALUES:
                A = PhiT_Phi + lam * np.eye(m, dtype=np.float32)
                B = Phi_train.T @ Y_train
                try:
                    W = np.linalg.solve(A.astype(np.float64), B.astype(np.float64)).astype(np.float32)
                except np.linalg.LinAlgError:
                    continue
                scores_tune = Phi_tune @ W
                pred_tune = np.argmax(scores_tune, axis=1)
                acc = np.mean(pred_tune == y_tune)
                if acc > best_acc:
                    best_acc = acc
                    best_m, best_gamma, best_lam = m, gamma, lam
                    best_centers = centers.copy()
                    best_W = W.copy()
                    print(f"tune: m={m} gamma={gamma} lam={lam} acc={acc:.4f}", file=sys.stderr)

    print(f"best tune acc={best_acc:.4f} m={best_m} gamma={best_gamma} lam={best_lam}", file=sys.stderr)

    m, gamma, lam = best_m, best_gamma, best_lam
    centers = kmeans(X, m, rng)
    Phi_all = rbf_kernel(X, centers, gamma)
    A = Phi_all.T @ Phi_all + lam * np.eye(m, dtype=np.float32)
    B = Phi_all.T @ np.eye(C, dtype=np.float32)[y_raw]
    W = np.linalg.solve(A.astype(np.float64), B.astype(np.float64)).astype(np.float32)

    out = struct.pack("<4i", 0x5242464B, d, m, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += struct.pack("<f", gamma)
    out += centers.astype("<f4").tobytes()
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

    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x5242464B) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], m = hd[2], C = hd[3];
    if (d != 64 || C != 10 || m <= 0 || m > 1000) { fprintf(stderr, "bad weights dims\n"); return 3; }

    float *ptr = (float *)(wb + 16);
    float *mean = ptr; ptr += d;
    float *std = ptr; ptr += d;
    float gamma = *ptr; ptr += 1;
    float *centers = ptr; ptr += (long)m * d;
    float *W = ptr; ptr += (long)m * C;

    long expected = 16 + 4L * (2 * d + 1 + (long)m * d + (long)m * C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *phi = malloc(sizeof(float) * m);
    float *scores = malloc(sizeof(float) * C);
    float *xnorm = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) xnorm[j] = (xi[j] - mean[j]) / std[j];

        for (int u = 0; u < m; u++) {
            float dist2 = 0.0f;
            const float *cu = centers + (long)u * d;
            for (int j = 0; j < d; j++) {
                float diff = xnorm[j] - cu[j];
                dist2 += diff * diff;
            }
            phi[u] = expf(-gamma * dist2);
        }

        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            for (int u = 0; u < m; u++) sum += phi[u] * W[(long)u * C + c];
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```