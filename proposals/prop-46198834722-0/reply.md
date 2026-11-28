```hypothesis
Family: label-nb (multinomial Naive Bayes with Laplace smoothing).
Why: Adult's 14 byte features (6 ordinal quantile-binned, 8 categorical) are all naturally categorical with ≤256 values. Naive Bayes is a strong baseline for this dataset, trains in one pass, has O(1) inference per feature, and stores only 2×14×256 log-probabilities. Tuning the smoothing constant α on the last 20% of train.in should close the gap to label-linear.
Failure signal: If dev accuracy stays ≤0.8524, the independence assumption is too lossy and we would need feature interactions (e.g., pairwise crosses) or a different family.
```

```python
"""label-nb: Multinomial Naive Bayes for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: int32 magic=0x4E424159, n_classes, n_features, n_values(=256);
float32 log_prior[n_classes]; float32 log_prob[n_classes][n_features][n_values]."""
import json, struct, sys

import numpy as np

ALPHAS = [0.1, 0.5, 1.0, 2.0, 5.0]
SEED = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_nb(X, y, n_classes, n_features, n_values, alpha):
    """Return log_prior, log_prob."""
    log_prior = np.zeros(n_classes, np.float32)
    log_prob = np.zeros((n_classes, n_features, n_values), np.float32)
    for c in range(n_classes):
        mask = (y == c)
        n_c = mask.sum()
        log_prior[c] = np.log(n_c / len(y))
        for f in range(n_features):
            counts = np.bincount(X[mask, f], minlength=n_values).astype(np.float64)
            counts += alpha
            log_prob[c, f] = np.log(counts / counts.sum()).astype(np.float32)
    return log_prior, log_prob


def predict_nb(X, log_prior, log_prob):
    n, d = X.shape
    scores = np.zeros((n, log_prior.shape[0]), np.float32)
    for c in range(log_prior.shape[0]):
        scores[:, c] = log_prior[c]
        for f in range(d):
            scores[:, c] += log_prob[c, f, X[:, f]]
    return scores.argmax(axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    n_classes = card["classes"]
    n_values = 256

    # Split: last 20% for tuning
    tune_sz = n // 5
    tr_idx = slice(0, n - tune_sz)
    tu_idx = slice(n - tune_sz, n)
    X_tr, y_tr = X[tr_idx], y[tr_idx]
    X_tu, y_tu = X[tu_idx], y[tu_idx]

    best_alpha, best_acc = 1.0, -1.0
    for alpha in ALPHAS:
        lp, lprob = train_nb(X_tr, y_tr, n_classes, d, n_values, alpha)
        pred = predict_nb(X_tu, lp, lprob)
        acc = (pred == y_tu).mean()
        if acc > best_acc:
            best_acc, best_alpha = acc, alpha

    # Retrain on all data with best alpha
    log_prior, log_prob = train_nb(X, y, n_classes, d, n_values, best_alpha)

    # Write weights
    magic = 0x4E424159  # "NBAY"
    out = struct.pack("<4i", magic, n_classes, d, n_values)
    out += log_prior.astype("<f4").tobytes()
    out += log_prob.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-nb inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte class index.
 * Weights format: int32 magic=0x4E424159, C, d, V(=256); float32 log_prior[C]; float32 log_prob[C][d][V]. */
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
    if (nw < 16 || hd[0] != 0x4E424159) { fprintf(stderr, "bad weights\n"); return 3; }
    int C = hd[1], d = hd[2], V = hd[3];
    if (C < 1 || C > 256 || V != 256 || d != 14) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + 4L * C + 4L * C * d * V;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *log_prior = (const float *)(hd + 4);
    const float *log_prob = log_prior + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float best_score = -INFINITY; unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            float score = log_prior[c];
            const float *lp_c = log_prob + (long)c * d * V;
            for (int f = 0; f < d; f++) {
                score += lp_c[(long)f * V + xi[f]];
            }
            if (score > best_score) { best_score = score; best_class = (unsigned char)c; }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```