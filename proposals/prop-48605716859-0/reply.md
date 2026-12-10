```hypothesis
Family: label-nbayes (diagonal Gaussian Naive Bayes per class).
Why: Optdigits has 64 ordinal pixels (0–16) with clear per-class intensity patterns; a generative model with class-conditional diagonals captures per-digit variance differences that logistic regression (label-linear) misses, while staying extremely fast at inference (10×64 Gaussian evaluations). It is distinct from existing discriminative/neighbour/tree families.
Failure signal: Dev accuracy ≤ 0.9613 (label-linear) or inference cost ≥ label-linear.
```
```python
"""Diagonal Gaussian Naive Bayes for fixed-size byte items (ordinal features).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic, single-threaded, numpy only. Exports per-class mean, inv_var, log_inv_var, log_prior."""
import json, struct, sys
import numpy as np

MAGIC = 0x4E424159  # 'Y' 'A' 'B' 'N' little-endian = 0x4E424159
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
    X_bytes = b"".join(records(sys.argv[2]))
    y_bytes = b"".join(r[:1] for r in records(sys.argv[3]))
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(y_bytes)
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(n, d).astype(np.float32)
    y = np.frombuffer(y_bytes, dtype=np.uint8).astype(np.int32)

    # Per-class statistics
    mu = np.zeros((C, d), dtype=np.float32)
    var = np.zeros((C, d), dtype=np.float32)
    count = np.zeros(C, dtype=np.int64)
    for c in range(C):
        mask = (y == c)
        cnt = mask.sum()
        count[c] = cnt
        if cnt > 0:
            Xc = X[mask]
            mu[c] = Xc.mean(axis=0)
            var[c] = Xc.var(axis=0) + EPS
        else:
            mu[c] = 0.0
            var[c] = 1.0

    inv_var = 1.0 / var
    log_inv_var = np.log(inv_var)
    log_prior = np.log(count.astype(np.float32) / n)

    # Pack weights: magic, d, C; then per class: mu[d], inv_var[d], log_inv_var[d], log_prior
    # All float32 little-endian
    hdr = struct.pack("<3i", MAGIC, d, C)
    body = b""
    for c in range(C):
        body += mu[c].astype("<f4").tobytes()
        body += inv_var[c].astype("<f4").tobytes()
        body += log_inv_var[c].astype("<f4").tobytes()
    body += log_prior.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(hdr + body)

if __name__ == "__main__":
    main()
```
```c
/* Diagonal Gaussian Naive Bayes inference: ./infer weights.bin in.rec N
 * Input record: d bytes (uint8 0..16). Output: one byte class index (argmax log-posterior). */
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
    if (nw < 12 || hd[0] != 0x4E424159) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || d < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12L + (long)C * (3L * d + 1) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 3);
    const float *inv_var = mu + (long)C * d;
    const float *log_inv_var = inv_var + (long)C * d;
    const float *log_prior = log_inv_var + (long)C * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *score = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            const float *mu_c = mu + (long)c * d;
            const float *iv_c = inv_var + (long)c * d;
            const float *liv_c = log_inv_var + (long)c * d;
            float s = log_prior[c];
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - mu_c[j];
                s += 0.5f * liv_c[j] - 0.5f * iv_c[j] * diff * diff;
            }
            score[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```