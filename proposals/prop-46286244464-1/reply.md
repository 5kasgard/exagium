```hypothesis
Family: label-gaussian (diagonal QDA with global standardization).
Why: Optdigits pixels are ordinal with similar scales; a per-class Gaussian with diagonal covariance captures feature variances per digit and often outperforms linear models on this dataset. Global standardization ensures equal footing for all pixels.
Failure signal: If dev accuracy <= 0.9613 (label-linear) or inference cost exceeds label-linear by >2x, the family does not meet the goal.
```

```python
"""label-gaussian: Diagonal QDA with global standardization.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic, single-threaded, stdlib+numpy only.
Weights format: magic 0x47415553 ("GAUS"), int32 d, C; float32 global_mean[d], global_std[d],
class_mean[C][d], class_var[C][d], class_log_prior[C]."""
import json, struct, sys
import numpy as np

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    Xf = X.astype(np.float64)
    # global standardization
    gmean = Xf.mean(axis=0)
    gstd = Xf.std(axis=0) + 1e-6
    Xz = (Xf - gmean) / gstd
    # per-class statistics
    cmean = np.zeros((C, d), dtype=np.float64)
    cvar = np.zeros((C, d), dtype=np.float64)
    log_prior = np.zeros(C, dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        Xc = Xz[mask]
        cnt = Xc.shape[0]
        log_prior[c] = np.log(cnt / n)
        cmean[c] = Xc.mean(axis=0)
        cvar[c] = Xc.var(axis=0) + 1e-6  # population variance
    # pack weights
    magic = 0x47415553  # "GAUS"
    out = struct.pack("<4i", magic, d, C, 0)  # reserved 0
    out += gmean.astype("<f4").tobytes()
    out += gstd.astype("<f4").tobytes()
    out += cmean.astype("<f4").tobytes()
    out += cvar.astype("<f4").tobytes()
    out += log_prior.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-gaussian infer: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: one byte class index.
 * Weights: magic 0x47415553, d, C, reserved; float32 global_mean[d], global_std[d],
 * class_mean[C][d], class_var[C][d], class_log_prior[C]. */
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
    if (nw < 16 || hd[0] != 0x47415553) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16 + 4L * (2L * d + 2L * C * d + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    const float *p = (const float *)(hd + 4);
    const float *gmean = p; p += d;
    const float *gstd = p; p += d;
    const float *cmean = p; p += (long)C * d;
    const float *cvar = p; p += (long)C * d;
    const float *log_prior = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xz = malloc(d * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xz[j] = (xi[j] - gmean[j]) / gstd[j];
        float best_score = 1e30f; int best_class = 0;
        for (int c = 0; c < C; c++) {
            float dist = 0.0f;
            const float *mc = cmean + (long)c * d;
            const float *vc = cvar + (long)c * d;
            for (int j = 0; j < d; j++) {
                float diff = xz[j] - mc[j];
                dist += diff * diff / vc[j] + logf(vc[j]);
            }
            dist -= 2.0f * log_prior[c];
            if (dist < best_score) { best_score = dist; best_class = c; }
        }
        unsigned char out = (unsigned char)best_class;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```