```hypothesis
Family: label-qda (diagonal Quadratic Discriminant Analysis with shrinkage).
Why: Optdigits pixels (0..16) have class-conditional variances that differ markedly (e.g., digit 1 uses few central pixels, digit 8 uses many). Linear models assume equal variance; diagonal QDA models per-class per-pixel variance with only 10×64×2 extra parameters. Shrinkage toward global variance prevents overfitting on the 2867 training samples. Inference is ~640 FMA ops/item (10 classes × 64 pixels), far cheaper than label-gbdt/knn.
Failure signal: Dev accuracy ≤ label-linear (0.9613) or dev accuracy < 0.97 with >2× label-linear latency.
```
```python
"""Diagonal QDA with shrinkage for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), stdlib+numpy, single thread.
Weights format (little-endian):
  int32 magic=0x44415144 ('DQAD'), d, C, _reserved
  float32 log_prior[C]
  float32 mu[C][d]
  float32 inv_var[C][d]
  float32 log_var[C][d]"""
import json, struct, sys
import numpy as np

SEED = 1
SHRINKAGE = 10.0   # pseudocount for variance regularization
VAR_FLOOR = 1e-3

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
    d = X.shape[1]
    C = card["classes"]
    Xf = X.astype(np.float32)

    rng = np.random.default_rng(SEED)  # for reproducibility if any shuffling needed (none here)

    # Global statistics for shrinkage target
    global_mean = Xf.mean(axis=0)
    global_var = Xf.var(axis=0) + VAR_FLOOR

    log_prior = np.zeros(C, np.float32)
    mu = np.zeros((C, d), np.float32)
    inv_var = np.zeros((C, d), np.float32)
    log_var = np.zeros((C, d), np.float32)

    for c in range(C):
        mask = (y == c)
        n_c = mask.sum()
        if n_c == 0:
            # Fallback: use global stats
            mu[c] = global_mean
            v = global_var.copy()
        else:
            Xc = Xf[mask]
            mu[c] = Xc.mean(axis=0)
            v = Xc.var(axis=0) + VAR_FLOOR
            # Shrink toward global variance
            v = (n_c * v + SHRINKAGE * global_var) / (n_c + SHRINKAGE)
        v = np.maximum(v, VAR_FLOOR)
        inv_var[c] = 1.0 / v
        log_var[c] = np.log(v)
        log_prior[c] = np.log(n_c / len(y))

    # Pack weights
    magic = 0x44415144  # 'DQAD'
    hdr = struct.pack("<4i", magic, d, C, 0)
    out = hdr
    out += log_prior.astype("<f4").tobytes()
    out += mu.astype("<f4").tobytes()
    out += inv_var.astype("<f4").tobytes()
    out += log_var.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Diagonal QDA inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: one byte class index (argmax log-posterior). */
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
    if (nw < 16 || hd[0] != 0x44415144) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || d < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * C + 12L * C * d;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *log_prior = (const float *)(hd + 4);
    const float *mu = log_prior + C;
    const float *inv_var = mu + (long)C * d;
    const float *log_var = inv_var + (long)C * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *score = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            float s = log_prior[c];
            const float *mu_c = mu + (long)c * d;
            const float *iv_c = inv_var + (long)c * d;
            const float *lv_c = log_var + (long)c * d;
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - mu_c[j];
                s += -0.5f * (diff * diff * iv_c[j] + lv_c[j]);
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