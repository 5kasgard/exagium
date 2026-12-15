```hypothesis
Family: label-nbayes (Gaussian Naive Bayes with z-scored features). Optdigits has 64 ordinal pixel features (0–16) and only 2867 training samples; generative models like Naive Bayes often beat discriminative linear models in this low-data regime because they have lower estimation variance. The conditional independence assumption is imperfect but reasonable for downsampled digits. Inference cost is O(C·d) like label-linear, with similar weight size (~5.7 KB). If dev accuracy does not exceed label-linear's 0.9613, it shows the independence assumption loses too much information or that discriminative training is crucial even here.
```
```python
import json, math, struct, sys

import numpy as np

MAGIC = 0x4E424159  # 'NBAY'
EPS = 1e-6


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]

    # Encode features: ordinal -> z-score using global statistics
    enc_means = np.zeros(d, np.float32)
    enc_stds = np.zeros(d, np.float32)
    Z = np.zeros_like(X, dtype=np.float32)
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float32)
        if t == "ordinal":
            mu = v.mean()
            sd = v.std()
            if sd < EPS:
                sd = 1.0
            enc_means[j] = mu
            enc_stds[j] = sd
            Z[:, j] = (v - mu) / sd
        else:
            # Fallback: treat as ordinal (not used in optdigits)
            mu = v.mean()
            sd = v.std()
            if sd < EPS:
                sd = 1.0
            enc_means[j] = mu
            enc_stds[j] = sd
            Z[:, j] = (v - mu) / sd

    # Class priors
    priors = np.bincount(y, minlength=C).astype(np.float32)
    priors = priors / priors.sum()
    log_priors = np.log(priors + EPS)

    # Per-class means and variances of encoded features
    class_means = np.zeros((C, d), np.float32)
    class_vars = np.zeros((C, d), np.float32)
    for c in range(C):
        mask = (y == c)
        if mask.sum() > 0:
            class_means[c] = Z[mask].mean(axis=0)
            class_vars[c] = Z[mask].var(axis=0) + EPS
        else:
            class_means[c] = 0.0
            class_vars[c] = 1.0

    # Write weights: magic, d, H=0, C, enc_means[d], enc_stds[d], log_priors[C], class_means[C*d], class_vars[C*d]
    out = struct.pack("<4i", MAGIC, d, 0, C)
    out += enc_means.astype("<f4").tobytes()
    out += enc_stds.astype("<f4").tobytes()
    out += log_priors.astype("<f4").tobytes()
    out += class_means.astype("<f4").tobytes()
    out += class_vars.astype("<f4").tobytes()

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
    if (nw < 16 || hd[0] != 0x4E424159) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (2L * d + C + 2L * C * d);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(hd + 4);
    float *enc_means = ptr; ptr += d;
    float *enc_stds  = ptr; ptr += d;
    float *log_priors = ptr; ptr += C;
    float *class_means = ptr; ptr += (long)C * d;
    float *class_vars  = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);
    const float LOG_2PI = logf(2.0f * M_PI);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) z[j] = (xi[j] - enc_means[j]) / enc_stds[j];
        for (int c = 0; c < C; c++) {
            float score = log_priors[c];
            const float *cm = class_means + (long)c * d;
            const float *cv = class_vars  + (long)c * d;
            for (int j = 0; j < d; j++) {
                float diff = z[j] - cm[j];
                score += -0.5f * (LOG_2PI + logf(cv[j])) - 0.5f * diff * diff / cv[j];
            }
            scores[c] = score;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```