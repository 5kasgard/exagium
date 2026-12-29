```hypothesis
Family: label-nystrom — Nyström approximation of a degree-2 polynomial kernel with 100 landmark points, solved by ridge regression. The polynomial kernel (x·z+1)² captures all pairwise pixel interactions critical for digit shapes, while Nyström reduces the 2145 explicit features to 100 landmark evaluations. Inference costs ~7400 multiply-adds (100×64 for kernel + 100×10 for output), targeting <15k Ir/item — well below label-gbdt's 41k — with accuracy competitive with the poly family's 0.9895 ceiling. Failure mode: <0.9791 dev accuracy (landmarks too few or polynomial kernel mismatched) or >1% train/infer numerical drift.
```
```python
"""label-nystrom: Nyström approximation of degree-2 polynomial kernel with ridge regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Weights format: magic 0x4E595354 ('N','Y','S','T'), m, d, C, degree, lambda;
float32 mean[d], inv_std[d], landmarks[m*d], W[m*C] (all little-endian)."""
import json, struct, sys

import numpy as np

SEED = 1
M = 100          # number of landmarks
LAMBDA = 1.0     # ridge regularization
DEGREE = 2       # polynomial kernel degree (fixed to 2)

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
    n, d = X.shape
    C = card["classes"]

    # Normalize features (z-score)
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std
    inv_std = 1.0 / std

    # Select landmarks deterministically
    rng = np.random.default_rng(SEED)
    land_idx = rng.choice(n, size=M, replace=False)
    Z = Xn[land_idx]  # (M, d)

    # Polynomial kernel K(x, z) = (x·z + 1)^2
    # K_train_land: (n, M)
    K = (Xn @ Z.T + 1.0) ** 2

    # One-hot labels
    Y = np.zeros((n, C), dtype=np.float64)
    Y[np.arange(n), y] = 1.0

    # Ridge regression: W = (K^T K + λI)^{-1} K^T Y
    KtK = K.T @ K
    KtY = K.T @ Y
    # Solve (KtK + λI) W = KtY
    A = KtK + LAMBDA * np.eye(M, dtype=np.float64)
    W = np.linalg.solve(A, KtY)  # (M, C)

    # Pack weights (little-endian float32)
    # Header: magic, m, d, C, degree, lambda
    hdr = struct.pack("<5if", 0x4E595354, M, d, C, DEGREE, np.float32(LAMBDA))
    body = (
        mean.astype("<f4").tobytes() +
        inv_std.astype("<f4").tobytes() +
        Z.astype("<f4").tobytes() +
        W.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(hdr + body)

if __name__ == "__main__":
    main()
```
```c
/* label-nystrom infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes (uint8 pixels). Output record: 1 byte (class 0..9).
 * Kernel: k(x,z) = (x·z + 1)^2 with z-score normalization.
 * Weights: magic 0x4E595354, m, d, C, degree, lambda; mean[d], inv_std[d], landmarks[m*d], W[m*C] (float32 LE). */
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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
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
    if (nw < 24) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = wb[0] | (wb[1] << 8) | (wb[2] << 16) | (wb[3] << 24);
    if (magic != 0x4E595354) { fprintf(stderr, "bad magic\n"); return 3; }
    int m = wb[4] | (wb[5] << 8) | (wb[6] << 16) | (wb[7] << 24);
    int d = wb[8] | (wb[9] << 8) | (wb[10] << 16) | (wb[11] << 24);
    int C = wb[12] | (wb[13] << 8) | (wb[14] << 16) | (wb[15] << 24);
    int degree = wb[16] | (wb[17] << 8) | (wb[18] << 16) | (wb[19] << 24);
    float lambda = *(float*)(wb + 20);
    (void)degree; (void)lambda; /* fixed to 2 and 1.0 */

    if (d != 64 || C != 10 || m != 100) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 24L + 4L * (2L * d + (long)m * d + (long)m * C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float*)(wb + 24);
    const float *inv_std = mean + d;
    const float *land = inv_std + d;                 /* m * d */
    const float *W = land + (long)m * d;             /* m * C */

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(sizeof(float) * d);
    float *kvec = malloc(sizeof(float) * m);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* normalize */
        for (int j = 0; j < d; j++) xnorm[j] = (xi[j] - mean[j]) * inv_std[j];

        /* kernel vector: k_i = (x·z_i + 1)^2 */
        for (int li = 0; li < m; li++) {
            float dot = 0.0f;
            const float *zi = land + (long)li * d;
            for (int j = 0; j < d; j++) dot += xnorm[j] * zi[j];
            float t = dot + 1.0f;
            kvec[li] = t * t;
        }

        /* scores = kvec^T W */
        for (int c = 0; c < C; c++) scores[c] = 0.0f;
        for (int li = 0; li < m; li++) {
            float kv = kvec[li];
            const float *wli = W + (long)li * C;
            for (int c = 0; c < C; c++) scores[c] += kv * wli[c];
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```