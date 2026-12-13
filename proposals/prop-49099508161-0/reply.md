```hypothesis
Family: label-nb (Naive Bayes with per-pixel categorical distributions).
Why: The 64 ordinal pixel features (0..16) have low cardinality; modeling each pixel's class-conditional distribution independently captures strong marginal signals with few parameters. Naive Bayes inference is O(d*C) additions, extremely fast, and often competitive on optdigits.
Failure signal: If dev accuracy falls below label-linear (0.9613), the independence assumption is too lossy for these correlated pixels.
```

```python
"""Naive Bayes for label tasks with fixed-size byte items (ordinal 0..16).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Uses Laplace smoothing alpha chosen on last 20% of train.in."""
import json, math, struct, sys

import numpy as np

SEED = 1
ALPHAS = [0.1, 0.5, 1.0, 2.0, 5.0]  # Laplace smoothing candidates
V = 17  # pixel values 0..16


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

    # Tuning split: last 20% in file order
    split = int(n * 0.8)
    X_tr, y_tr = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    best_alpha = ALPHAS[0]
    best_acc = -1.0

    for alpha in ALPHAS:
        # Prior counts
        prior_counts = np.bincount(y_tr, minlength=C).astype(np.float64)
        log_prior = np.log((prior_counts + alpha) / (prior_counts.sum() + alpha * C))

        # Conditional counts: shape (C, d, V)
        cond_counts = np.zeros((C, d, V), dtype=np.float64)
        for c in range(C):
            mask = (y_tr == c)
            if mask.any():
                Xc = X_tr[mask]
                for j in range(d):
                    vals, cnts = np.unique(Xc[:, j], return_counts=True)
                    cond_counts[c, j, vals] = cnts

        # Log conditional probabilities with Laplace smoothing
        log_cond = np.log((cond_counts + alpha) / (cond_counts.sum(axis=2, keepdims=True) + alpha * V))

        # Evaluate on tuning set
        scores = log_prior[None, :] + np.sum(log_cond[:, X_tune.T, np.arange(d)], axis=1).T  # (n_tune, C)
        pred = np.argmax(scores, axis=1)
        acc = (pred == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_alpha = alpha

    # Retrain on all data with best_alpha
    prior_counts = np.bincount(y, minlength=C).astype(np.float64)
    log_prior = np.log((prior_counts + best_alpha) / (prior_counts.sum() + best_alpha * C))

    cond_counts = np.zeros((C, d, V), dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        if mask.any():
            Xc = X[mask]
            for j in range(d):
                vals, cnts = np.unique(Xc[:, j], return_counts=True)
                cond_counts[c, j, vals] = cnts

    log_cond = np.log((cond_counts + best_alpha) / (cond_counts.sum(axis=2, keepdims=True) + best_alpha * V))

    # Write weights.bin
    # Magic: 0x4E424C31 ('NBL1' little-endian), d, C, V
    # Then float32 log_prior[C], then float32 log_cond[C][d][V] (C-major, then d, then V)
    magic = 0x4E424C31
    out = struct.pack("<4i", magic, d, C, V)
    out += log_prior.astype(np.float32).tobytes()
    out += log_cond.astype(np.float32).tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Naive Bayes for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels 0..16). Output: one byte class (argmax log prob). */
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
    if (nw < 16 || hd[0] != 0x4E424C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], V = hd[3];
    if (C < 1 || C > 256 || V < 1 || V > 256 || d < 1) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16L + 4L * C + 4L * C * d * V;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *log_prior = (const float *)(hd + 4);
    const float *log_cond = log_prior + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = log_prior[c];
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            if (v >= V) v = V - 1;  // clamp just in case
            for (int c = 0; c < C; c++) {
                scores[c] += log_cond[((long)c * d + j) * V + v];
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```