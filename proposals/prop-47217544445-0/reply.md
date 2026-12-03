```hypothesis
Family: label-lda (Linear Discriminant Analysis). LDA finds discriminative linear projections that maximize between-class vs within-class scatter, well-suited for 8x8 digit pixels where classes have distinct covariance structure. It should exceed label-linear's 96.1% dev accuracy with comparable or lower CPU cost (one 64→9 projection + 10 centroid distances vs 64×10 table lookups). If dev accuracy ≤ 96.1% or instructions/item ≥ 5059, the hypothesis fails.
```
```python
import json, struct, sys
import numpy as np

SEED, REG = 1, 1e-4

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
    d, C = X.shape[1], card["classes"]
    Xf = X.astype(np.float64)

    # Class means and counts
    means = np.zeros((C, d), np.float64)
    counts = np.zeros(C, np.int64)
    for c in range(C):
        m = (y == c)
        if m.any():
            means[c] = Xf[m].mean(0)
            counts[c] = m.sum()
    gmean = Xf.mean(0)

    # Within-class scatter
    Sw = np.zeros((d, d), np.float64)
    for c in range(C):
        m = (y == c)
        if m.sum() > 1:
            Xc = Xf[m] - means[c]
            Sw += Xc.T @ Xc
    Sw += REG * np.eye(d)

    # Weighted centered class means: C x d
    M = np.zeros((C, d), np.float64)
    for c in range(C):
        if counts[c] > 0:
            M[c] = np.sqrt(counts[c]) * (means[c] - gmean)

    # LDA via SVD of L^{-T} M^T where Sw = L L^T
    L = np.linalg.cholesky(Sw)
    Z = np.linalg.solve(L, M.T)   # d x C
    Y = Z.T                       # C x d
    _, _, Vt = np.linalg.svd(Y, full_matrices=False)  # Vt: C x d, singular values descending
    k = min(C - 1, d)
    W = Vt[:k].T.astype(np.float32)  # d x k

    # Class centroids in LDA space
    cents = (means @ W).astype(np.float32)  # C x k

    # Save: magic, d, k, C; W (d*k); cents (C*k)
    out = struct.pack("<4i", 0x4C444131, d, k, C)
    out += W.astype("<f4").tobytes()
    out += cents.astype("<f4").tobytes()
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
    long nw, nx=0, N=atol(argv[3]), pos=0;
    int32_t *hd = (int32_t*)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4C444131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d=hd[1], k=hd[2], C=hd[3];
    if (C<1 || C>256 || k<1 || k>d || nw != 16 + 4L*((long)d*k + (long)C*k)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float*)(hd+4);
    const float *cents = W + (long)d*k;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *proj = malloc(sizeof(float)*k);
    for (long i=0; i<N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }
        for (int j=0; j<k; j++) proj[j] = 0.0f;
        for (int j=0; j<d; j++) {
            float xv = (float)xi[j];
            const float *wj = W + (long)j*k;
            for (int l=0; l<k; l++) proj[l] += xv * wj[l];
        }
        unsigned char best = 0;
        float best_dist = 1e30f;
        for (int c=0; c<C; c++) {
            const float *ct = cents + (long)c*k;
            float dist = 0.0f;
            for (int l=0; l<k; l++) { float df = proj[l]-ct[l]; dist += df*df; }
            if (dist < best_dist) { best_dist = dist; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```