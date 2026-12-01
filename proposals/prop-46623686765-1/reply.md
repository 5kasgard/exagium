```hypothesis
Family: label-nb (Naive Bayes with Laplace smoothing on ordinal pixel counts).
Why: Optdigits has 64 ordinal features (0–16) with strong per-class pixel distributions; NB is a classic strong baseline for such discrete data and is extremely fast (only additions + table lookups) with a tiny model (~44 KB).
Failure signal: If dev accuracy falls below 0.95 (label-linear is 0.961), it shows pixel correlations are too critical for NB to capture.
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

def train_nb(X, y, C, d, B, alpha):
    class_counts = np.bincount(y, minlength=C).astype(np.float64)
    log_prior = np.log((class_counts + alpha) / (class_counts.sum() + C * alpha)).astype(np.float32)

    counts = np.zeros((C, d, B), dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        if not mask.any():
            continue
        Xc = X[mask]
        for j in range(d):
            hist = np.bincount(Xc[:, j], minlength=B).astype(np.float64)
            counts[c, j] = hist
    counts += alpha
    totals = counts.sum(axis=2, keepdims=True)
    log_prob = np.log(counts / totals).astype(np.float32)
    return log_prior, log_prob

def evaluate_nb(X, y, log_prior, log_prob):
    d = log_prob.shape[1]
    scores = log_prior[:, None] + np.sum(log_prob[:, np.arange(d), X.T], axis=1)
    return (scores.argmax(axis=0) == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    B = 17  # pixel counts 0..16

    # Tuning split: last 20% in file order
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    best_alpha = 1.0
    best_acc = -1.0
    for alpha in (0.1, 0.5, 1.0, 2.0, 5.0):
        log_prior, log_prob = train_nb(X_train, y_train, C, d, B, alpha)
        acc = evaluate_nb(X_tune, y_tune, log_prior, log_prob)
        if acc > best_acc:
            best_acc, best_alpha = acc, alpha

    log_prior, log_prob = train_nb(X, y, C, d, B, best_alpha)

    magic = 0x4E424159  # 'Y','A','B','N' little-endian
    out = struct.pack("<4i", magic, C, d, B)
    out += log_prior.astype("<f4").tobytes()
    out += log_prob.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x4E424159) { fprintf(stderr, "bad weights\n"); return 3; }
    int C = hd[1], d = hd[2], B = hd[3];
    if (C < 1 || C > 256 || d < 1 || B < 1) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16 + 4L * C + 4L * C * d * B;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *log_prior = (const float *)(hd + 4);
    const float *log_prob = log_prior + C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float best_score = -INFINITY;
        unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            float score = log_prior[c];
            for (int j = 0; j < d; j++) {
                int v = xi[j];
                score += log_prob[(long)c * d * B + (long)j * B + v];
            }
            if (score > best_score) {
                best_score = score;
                best_class = (unsigned char)c;
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```