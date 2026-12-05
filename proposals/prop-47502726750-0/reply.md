```hypothesis
Family: label-lda (Linear Discriminant Analysis).
Why: LDA finds a low-dimensional projection (9D for 10 classes) that maximizes between-class variance relative to within-class variance, exploiting the shared-covariance structure of handwritten digits. It often matches or exceeds logistic regression on optdigits while keeping inference cost similar (one small matrix multiply + 10 centroid distances).
Failure: If dev accuracy ≤ 0.9613 (label-linear) or inference cost exceeds label-linear significantly.
```
```python
import json, struct, sys
import numpy as np

SEED = 1
REG = 1e-4
K = 9  # C-1 for 10 classes

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 64 and C == 10

    rng = np.random.default_rng(SEED)

    # Z-score per pixel using training data
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Z = (Xf - mean) / std  # n x d

    n = Z.shape[0]
    # Class means
    class_means = np.zeros((C, d), dtype=np.float64)
    class_counts = np.zeros(C, dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        class_counts[c] = mask.sum()
        if class_counts[c] > 0:
            class_means[c] = Z[mask].mean(axis=0)

    # Within-class scatter Sw
    Sw = np.zeros((d, d), dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        Zc = Z[mask] - class_means[c]
        Sw += Zc.T @ Zc

    # Between-class scatter Sb
    overall_mean = Z.mean(axis=0)
    Sb = np.zeros((d, d), dtype=np.float64)
    for c in range(C):
        diff = class_means[c] - overall_mean
        Sb += class_counts[c] * np.outer(diff, diff)

    # Regularize and solve generalized eigenproblem via whitening
    Sw_reg = Sw + REG * np.eye(d)
    L = np.linalg.cholesky(Sw_reg)
    Linv = np.linalg.inv(L)
    M = Linv @ Sb @ Linv.T
    eigvals, eigvecs = np.linalg.eigh(M)

    # Top K eigenvectors (largest eigenvalues)
    idx = np.argsort(eigvals)[::-1][:K]
    V = eigvecs[:, idx]
    P = Linv.T @ V  # d x K projection matrix

    # Project class means to K-dim space
    centroids = class_means @ P  # C x K

    # Save weights: magic "LDA1" (0x3141444C little-endian), d, K, C, mean[d], std[d], P[d*K], centroids[C*K]
    magic = 0x3141444C
    out = struct.pack("<4i", magic, d, K, C)
    out += np.array(mean, dtype=np.float32).tobytes()
    out += np.array(std, dtype=np.float32).tobytes()
    out += np.array(P, dtype=np.float32).tobytes()
    out += np.array(centroids, dtype=np.float32).tobytes()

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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x3141444C) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || K != 9 || C != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }

    long expected = 16 + 4L * (d + d + d * K + C * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    float *mean = (float *)(wb + 16);
    float *std = mean + d;
    float *P = std + d;
    float *centroids = P + d * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(d * sizeof(float));
    float *y = malloc(K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mean[j]) / std[j];
        }

        for (int u = 0; u < K; u++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) {
                sum += z[j] * P[j * K + u];
            }
            y[u] = sum;
        }

        float best_dist = 1e30f;
        unsigned char best_c = 0;
        for (int c = 0; c < C; c++) {
            float dist = 0.0f;
            for (int u = 0; u < K; u++) {
                float diff = y[u] - centroids[c * K + u];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_c = (unsigned char)c;
            }
        }
        put_rec(stdout, &best_c, 1);
    }

    free(z); free(y);
    return 0;
}
```