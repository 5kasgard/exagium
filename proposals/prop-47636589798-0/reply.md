```hypothesis
Gaussian Naive Bayes with per-class per-pixel log-likelihood lookup tables (17 values per pixel).
Optdigits pixels are 0–16 ordinal counts; NB models each pixel independently per class,
capturing class-conditional distributions without heavy computation.
Training is a single pass (means/variances) plus a tiny grid search on the tuning split for variance smoothing.
Inference sums 64 precomputed floats per class (10 classes) → ~640 adds/item, far cheaper than MLP/GBDT.
If dev accuracy ≤ 0.961 (label-linear) or latency ≥ label-linear, the family does not improve.
```
```python
"""Gaussian Naive Bayes with per-pixel lookup tables (0..16).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Chooses variance smoothing on the tuning split (last 20%),
then trains on all data. Exports: magic, d, C, log_prior[C], table[C][d][17] (float32)."""
import json, math, struct, sys

import numpy as np

SEED = 1
SMOOTH_CANDIDATES = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]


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
    n = X.shape[0]
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    best_acc, best_smooth = -1.0, SMOOTH_CANDIDATES[0]
    for smooth in SMOOTH_CANDIDATES:
        # compute class stats on train portion
        prior = np.zeros(C, np.float64)
        mean = np.zeros((C, d), np.float64)
        var = np.zeros((C, d), np.float64)
        for c in range(C):
            mask = (y_tr == c)
            cnt = mask.sum()
            if cnt == 0:
                continue
            prior[c] = cnt
            Xc = X_tr[mask].astype(np.float64)
            mean[c] = Xc.mean(axis=0)
            var[c] = Xc.var(axis=0) + smooth
        prior = prior / prior.sum()
        log_prior = np.log(prior + 1e-12)

        # build lookup table
        table = np.zeros((C, d, 17), np.float64)
        for c in range(C):
            for j in range(d):
                mu, vr = mean[c, j], var[c, j]
                for v in range(17):
                    table[c, j, v] = -0.5 * math.log(2 * math.pi * vr) - 0.5 * (v - mu) ** 2 / vr

        # evaluate on tuning
        correct = 0
        for xi, yi in zip(X_tune, y_tune):
            scores = log_prior.copy()
            for c in range(C):
                for j in range(d):
                    scores[c] += table[c, j, xi[j]]
            pred = np.argmax(scores)
            if pred == yi:
                correct += 1
        acc = correct / len(y_tune)
        if acc > best_acc:
            best_acc, best_smooth = acc, smooth

    # retrain on all data with best_smooth
    prior = np.zeros(C, np.float64)
    mean = np.zeros((C, d), np.float64)
    var = np.zeros((C, d), np.float64)
    for c in range(C):
        mask = (y == c)
        cnt = mask.sum()
        if cnt == 0:
            continue
        prior[c] = cnt
        Xc = X[mask].astype(np.float64)
        mean[c] = Xc.mean(axis=0)
        var[c] = Xc.var(axis=0) + best_smooth
    prior = prior / prior.sum()
    log_prior = np.log(prior + 1e-12)

    table = np.zeros((C, d, 17), np.float64)
    for c in range(C):
        for j in range(d):
            mu, vr = mean[c, j], var[c, j]
            for v in range(17):
                table[c, j, v] = -0.5 * math.log(2 * math.pi * vr) - 0.5 * (v - mu) ** 2 / vr

    # write weights.bin
    magic = 0x4E42414C  # 'LABN'
    hdr = struct.pack("<3i", magic, d, C)
    out = hdr + log_prior.astype("<f4").tobytes() + table.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Gaussian Naive Bayes inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels 0..16). Output: one byte class (argmax).
 * Weights format: int32 magic(0x4E42414C), d, C; float32 log_prior[C]; float32 table[C][d][17]. */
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
    if (nw < 12 || hd[0] != 0x4E42414C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != 64 || C != 10) { fprintf(stderr, "unexpected d/C\n"); return 3; }
    long expected = 12 + 4L * C + 4L * C * d * 17;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *log_prior = (const float *)(hd + 3);
    const float *table = log_prior + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(scores, log_prior, C * sizeof(float));
        for (int c = 0; c < C; c++) {
            const float *tc = table + ((long)c * d * 17);
            for (int j = 0; j < d; j++) {
                scores[c] += tc[j * 17 + xi[j]];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```