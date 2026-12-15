```hypothesis
Family: label-nb (Naive Bayes with Laplace smoothing). Adult features are already discretized (ordinal quantile bins, categorical indices), making them ideal for multinomial Naive Bayes. It trains instantly, has no randomness, and inference is just 14*2 table lookups and adds per item – far cheaper than label-linear. If dev accuracy falls below label-linear's 0.8524, the hypothesis fails.
```
```python
"""Naive Bayes for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (fixed seed), single-threaded, stdlib+numpy only.
Features are treated as categorical with 256 possible values (0-255).
Laplace smoothing alpha chosen on last 20% of train.in (file order)."""
import json, struct, sys
import numpy as np

ALPHAS = [0.1, 0.5, 1.0, 2.0, 5.0]
MAGIC = 0x4E414956  # "NAIV" little-endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_nb(X, y, alpha, C=2, V=256):
    n, d = X.shape
    # class counts
    class_counts = np.bincount(y, minlength=C).astype(np.float64)
    log_prior = np.log((class_counts + alpha) / (n + C * alpha))
    # feature-value counts per class: shape (d, V, C)
    counts = np.zeros((d, V, C), dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        if not mask.any():
            continue
        Xc = X[mask]
        for j in range(d):
            vals = Xc[:, j]
            np.add.at(counts[j, :, c], vals, 1)
    # smooth and log
    counts += alpha
    counts /= (class_counts + V * alpha).reshape(1, 1, C)
    log_prob = np.log(counts, dtype=np.float32)
    return log_prior.astype(np.float32), log_prob

def evaluate(X, y, log_prior, log_prob):
    n, d = X.shape
    scores = np.zeros((n, 2), dtype=np.float32)
    scores[:, 0] = log_prior[0]
    scores[:, 1] = log_prior[1]
    for j in range(d):
        scores[:, 0] += log_prob[j, X[:, j], 0]
        scores[:, 1] += log_prob[j, X[:, j], 1]
    pred = np.argmax(scores, axis=1)
    return np.mean(pred == y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(y)
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    best_alpha = ALPHAS[0]
    best_acc = -1.0
    for alpha in ALPHAS:
        log_prior, log_prob = train_nb(X_tr, y_tr, alpha, C)
        acc = evaluate(X_val, y_val, log_prior, log_prob)
        if acc > best_acc:
            best_acc = acc
            best_alpha = alpha

    # retrain on full data
    log_prior, log_prob = train_nb(X, y, best_alpha, C)

    # write weights.bin
    # header: magic, d, C, V (256)
    header = struct.pack("<4i", MAGIC, d, C, 256)
    out = header
    out += log_prior.tobytes()
    out += log_prob.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Naive Bayes inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index). */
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
    if (nw < 16 || hd[0] != 0x4E414956) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], V = hd[3];
    if (C != 2 || V != 256 || d != 14) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 16 + 4L * C + 4L * d * V * C;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *log_prior = (const float *)(hd + 4);
    const float *log_prob = (const float *)(log_prior + C);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        score[0] = log_prior[0];
        score[1] = log_prior[1];
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            const float *lp = log_prob + ((long)j * V + v) * C;
            score[0] += lp[0];
            score[1] += lp[1];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```