```hypothesis
Family: label-lda (Linear Discriminant Analysis linear classifier). LDA derives the optimal linear decision boundary under Gaussian shared-covariance assumptions, which fits the 8x8 pixel digit structure well. It avoids iterative training (fully deterministic, single-pass), yields a compact linear model (640 weights + 64 encoding params), and runs in ~640 FMAs/item. Expected to exceed label-linear's 96.1% dev accuracy. Failure would show if class covariances differ strongly or regularization harms the small-sample covariance estimate.
```
```python
import json, struct, sys
import numpy as np

SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]

    # Encode: z-score per pixel (ordinal)
    X = X_bytes.astype(np.float64)
    means = X.mean(axis=0)
    stds = X.std(axis=0)
    stds[stds == 0] = 1.0
    X = (X - means) / stds

    # Class statistics
    class_means = np.zeros((C, d), dtype=np.float64)
    priors = np.zeros(C, dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        n_c = mask.sum()
        priors[c] = n_c / len(y)
        class_means[c] = X[mask].mean(axis=0)

    # Within-class scatter Sw
    Sw = np.zeros((d, d), dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        Xc = X[mask] - class_means[c]
        Sw += Xc.T @ Xc

    # Regularized inverse
    reg = 1e-4 * np.trace(Sw) / d
    Sw_reg = Sw + reg * np.eye(d)
    Sw_inv = np.linalg.inv(Sw_reg)

    # LDA linear classifier: score_c = x^T Sw^{-1} mu_c - 0.5 mu_c^T Sw^{-1} mu_c + log prior_c
    W = (Sw_inv @ class_means.T).astype(np.float32)  # d x C, row-major
    b = np.zeros(C, dtype=np.float32)
    for c in range(C):
        b[c] = -0.5 * class_means[c] @ Sw_inv @ class_means[c] + np.log(priors[c])
    b = b.astype(np.float32)

    # Write weights: magic, d, C, reserved; means[d], stds[d], W[d*C], b[C] (all float32 LE)
    out = struct.pack("<4i", 0x4C444131, d, C, 0)
    out += means.astype(np.float32).tobytes()
    out += stds.astype(np.float32).tobytes()
    out += W.tobytes()
    out += b.tobytes()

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
    if (nw < 16 || hd[0] != 0x4C444131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 2 + (long)d * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *means = (const float *)(hd + 4);
    const float *stds = means + d;
    const float *W = stds + d;
    const float *b = W + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) z[j] = (xi[j] - means[j]) / stds[j];

        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < d; j++) sum += z[j] * W[(long)j * C + c];
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```