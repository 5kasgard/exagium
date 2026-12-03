```hypothesis
Family: label-lda (Linear Discriminant Analysis with per-feature standardization).
Why: LDA's closed-form solution maximizes between-class / within-class variance, often outperforming logistic regression on small, structured vision tasks like optdigits. The 3 KB weight matrix (vs label-linear's 640 KB) fits entirely in L1 cache, so despite ~800 FLOPs/item the memory-bound latency should be lower. Generative Gaussian assumption suits the 0–16 pixel-count distribution.
Failure signal: dev accuracy < 0.9613 (label-linear's score) means the generative bias hurts more than the cache win helps.
```

```python
import json, struct, sys
import numpy as np

SEED = 1
REG = 1e-4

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
    d = X.shape[1]

    # Standardize ordinal features (all 64 are ordinal)
    mean = X.mean(axis=0).astype(np.float64)
    std = X.std(axis=0).astype(np.float64)
    std[std == 0] = 1.0
    Xz = (X - mean) / std

    # Class statistics
    class_counts = np.bincount(y, minlength=C).astype(np.float64)
    class_means = np.zeros((C, d), dtype=np.float64)
    for c in range(C):
        class_means[c] = Xz[y == c].mean(axis=0)
    overall_mean = Xz.mean(axis=0)

    # Within-class scatter Sw
    Sw = np.zeros((d, d), dtype=np.float64)
    for c in range(C):
        Xc = Xz[y == c] - class_means[c]
        Sw += Xc.T @ Xc
    Sw += REG * np.eye(d)

    # Between-class scatter Sb
    Sb = np.zeros((d, d), dtype=np.float64)
    for c in range(C):
        diff = (class_means[c] - overall_mean).reshape(-1, 1)
        Sb += class_counts[c] * (diff @ diff.T)

    # Generalized eigenproblem: Sw^-1 Sb v = lambda v via Cholesky
    L = np.linalg.cholesky(Sw)
    Linv = np.linalg.inv(L)
    M = Linv @ Sb @ Linv.T
    eigvals, eigvecs = np.linalg.eigh(M)
    idx = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, idx]
    k = min(C - 1, d)
    V = Linv.T @ eigvecs[:, :k]

    # Deterministic sign: first non-zero element positive
    for j in range(k):
        nz = np.nonzero(V[:, j])[0]
        if len(nz) and V[nz[0], j] < 0:
            V[:, j] = -V[:, j]

    # Projected class means
    class_means_proj = class_means @ V

    # Pack weights: magic, d, k, C; mean[d]; inv_std[d]; proj[d][k]; class_means_proj[C][k]
    magic = 0x4C444131  # "LDA1"
    out = struct.pack("<4i", magic, d, k, C)
    out += mean.astype(np.float32).tobytes()
    out += (1.0 / std).astype(np.float32).tobytes()
    out += V.astype(np.float32).tobytes()
    out += class_means_proj.astype(np.float32).tobytes()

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
    if (nw < 16 || hd[0] != 0x4C444131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], k = hd[2], C = hd[3];
    if (C < 1 || C > 256 || k < 1 || k > d || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * d * 2 + 4L * d * k + 4L * C * k;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *inv_std = mean + d;
    const float *proj = inv_std + d;
    const float *class_means = proj + (long)d * k;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * k);
    float *dist = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        for (int c = 0; c < k; c++) z[c] = 0.0f;
        for (int j = 0; j < d; j++) {
            float xj = (xi[j] - mean[j]) * inv_std[j];
            const float *pj = proj + (long)j * k;
            for (int c = 0; c < k; c++) z[c] += xj * pj[c];
        }
        for (int c = 0; c < C; c++) {
            const float *cm = class_means + (long)c * k;
            float d2 = 0.0f;
            for (int m = 0; m < k; m++) {
                float diff = z[m] - cm[m];
                d2 += diff * diff;
            }
            dist[c] = d2;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (dist[c] < dist[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```