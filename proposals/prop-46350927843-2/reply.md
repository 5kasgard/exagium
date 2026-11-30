```hypothesis
Family: label-naivebayes. A multinomial Naive Bayes over the 16 positional byte features with Laplace smoothing.
Why: Text character prediction benefits from strong conditional independence assumptions; the model is tiny (1 MB weights), trains in one pass, and inference is O(16*65) additions.
Failure: If dev accuracy ≤ label-linear (0.3375) or inference cost > label-linear (665 ns/item).
```

```python
import json, struct, sys
import numpy as np

def read_records(path):
    data = open(path, "rb").read()
    out = []
    i = 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    V = 256
    X_recs = read_records(sys.argv[2])
    y_recs = read_records(sys.argv[3])
    n = len(X_recs)
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(n, d)
    y = np.array([r[0] for r in y_recs], dtype=np.int64)

    # last 20% for tuning
    tune_size = n // 5
    train_size = n - tune_size
    X_train, y_train = X[:train_size], y[:train_size]
    X_tune, y_tune = X[train_size:], y[train_size:]

    # counts on training part
    class_counts = np.bincount(y_train, minlength=C).astype(np.float64)
    cond_counts = np.zeros((d, V, C), dtype=np.float64)
    for i in range(train_size):
        xi = X_train[i]
        yi = y_train[i]
        for j in range(d):
            cond_counts[j, xi[j], yi] += 1.0

    # hyperparameter search on tuning split
    best_alpha = 1.0
    best_acc = -1.0
    for alpha in (0.1, 0.5, 1.0, 2.0, 5.0):
        log_prior = np.log((class_counts + alpha) / (class_counts.sum() + C * alpha))
        log_cond = np.log((cond_counts + alpha) / (class_counts.reshape(1,1,C) + V * alpha))
        correct = 0
        for i in range(tune_size):
            xi = X_tune[i]
            scores = log_prior.copy()
            for j in range(d):
                scores += log_cond[j, xi[j], :]
            if np.argmax(scores) == y_tune[i]:
                correct += 1
        acc = correct / tune_size
        if acc > best_acc:
            best_acc = acc
            best_alpha = alpha

    # retrain on full data with best alpha
    class_counts_full = np.bincount(y, minlength=C).astype(np.float64)
    cond_counts_full = np.zeros((d, V, C), dtype=np.float64)
    for i in range(n):
        xi = X[i]
        yi = y[i]
        for j in range(d):
            cond_counts_full[j, xi[j], yi] += 1.0
    log_prior = np.log((class_counts_full + best_alpha) / (class_counts_full.sum() + C * best_alpha))
    log_cond = np.log((cond_counts_full + best_alpha) / (class_counts_full.reshape(1,1,C) + V * best_alpha))

    # write weights
    magic = 0x4E424159  # 'N''B''A''Y' little-endian
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<4i", magic, d, C, V))
        f.write(log_prior.astype(np.float32).tobytes())
        f.write(log_cond.astype(np.float32).tobytes())

if __name__ == "__main__":
    main()
```

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    int d = hd[1], C = hd[2], V = hd[3];
    if (d != 16 || C != 65 || V != 256) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16 + 4L * (C + (long)d * V * C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *log_prior = (const float *)(hd + 4);
    const float *log_cond = log_prior + C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(scores, log_prior, C * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *row = log_cond + ((long)j * V + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += row[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```