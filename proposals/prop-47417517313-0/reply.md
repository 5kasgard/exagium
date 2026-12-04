```hypothesis
Family: label-naivebayes (Gaussian Naive Bayes with variance smoothing).  
Why: The 8×8 optdigits pixels are ordinal counts 0–16; per-class Gaussian densities capture the distinct stroke intensities of each digit better than a single linear decision boundary, while remaining extremely fast at inference (≈640 FLOPs/item). The independence assumption is a reasonable first approximation for these small images.  
Failure signal: If dev accuracy ≤ 0.9613 (label-linear) or inference cost exceeds label-linear, the independence assumption is too strong or the smoothing heuristic is inadequate.
```

```python
"""Gaussian Naive Bayes for fixed-size byte items (ordinal features).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy.
Weights format: int32 magic 0x4E414942, d, C; float32 epsilon;
then per class: float32 log_prior, float32 mean[d], float32 var[d]."""
import json, math, struct, sys

import numpy as np

SEED = 1
EPS_CANDIDATES = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
MAGIC = 0x4E414942  # "BAIN" little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_gnb(X, y, C, eps):
    """Return log_prior[C], mean[C,d], var[C,d] (float64)."""
    n, d = X.shape
    log_prior = np.zeros(C, dtype=np.float64)
    mean = np.zeros((C, d), dtype=np.float64)
    var = np.zeros((C, d), dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        nc = mask.sum()
        log_prior[c] = math.log(nc / n)
        Xc = X[mask].astype(np.float64)
        mean[c] = Xc.mean(axis=0)
        # variance with Bessel's correction? Use MLE (ddof=0) for consistency with infer.
        var[c] = Xc.var(axis=0, ddof=0) + eps
    return log_prior, mean, var


def predict_gnb(X, log_prior, mean, var):
    """Return predicted class for each row of X (uint8)."""
    n, d = X.shape
    C = log_prior.shape[0]
    Xf = X.astype(np.float64)
    scores = np.zeros((n, C), dtype=np.float64)
    for c in range(C):
        diff = Xf - mean[c]
        scores[:, c] = log_prior[c] - 0.5 * np.sum(np.log(2 * math.pi * var[c]) + diff * diff / var[c], axis=1)
    return np.argmax(scores, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # Load all training data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    # Tuning split: last 20% in file order
    tune_sz = n // 5
    train_idx = np.arange(n - tune_sz)
    tune_idx = np.arange(n - tune_sz, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    best_eps = EPS_CANDIDATES[0]
    best_acc = -1.0
    for eps in EPS_CANDIDATES:
        log_prior, mean, var = train_gnb(X_train, y_train, C, eps)
        pred = predict_gnb(X_tune, log_prior, mean, var)
        acc = (pred == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_eps = eps

    # Retrain on full data with best_eps
    log_prior, mean, var = train_gnb(X, y, C, best_eps)

    # Pack weights.bin
    # Header: magic, d, C (int32), epsilon (float32)
    hdr = struct.pack("<iiif", MAGIC, d, C, best_eps)
    body = bytearray()
    for c in range(C):
        body += struct.pack("<f", log_prior[c])
        body += struct.pack(f"<{d}f", *mean[c].astype(np.float32))
        body += struct.pack(f"<{d}f", *var[c].astype(np.float32))
    open(sys.argv[4], "wb").write(hdr + body)


if __name__ == "__main__":
    main()
```

```c
/* Gaussian Naive Bayes inference for label tasks.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (pixels). Output: one byte class index. */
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
    if (nw < 16) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x4E414942) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], C = hdr[2];
    float eps = *(float *)(hdr + 3);
    if (d <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 16 + (size_t)C * (4 + 8 * d);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hdr + 4);  // after header
    const float *log_prior = p; p += C;
    const float *mean = p; p += (size_t)C * d;
    const float *var  = p; p += (size_t)C * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(C * sizeof(float));
    const float log2pi = logf(2.0f * M_PI);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) {
            float s = log_prior[c];
            const float *mc = mean + (size_t)c * d;
            const float *vc = var  + (size_t)c * d;
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - mc[j];
                float v = vc[j] + eps;
                s += -0.5f * (log2pi + logf(v) + diff * diff / v);
            }
            scores[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```