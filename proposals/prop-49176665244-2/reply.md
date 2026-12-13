```hypothesis
Naive Bayes with Laplace smoothing on the per-byte values (treating all 14 features as categorical) is a strong baseline for tabular data with binned features. It is extremely fast at inference (only 14×2 log-probability lookups and adds per item) and often competitive with linear models when features are weakly correlated. On Adult, if it exceeds 0.8524 accuracy, it beats label-linear; if it matches within 0.001 but is faster (lower Ir/item), it meets the cost goal. If it falls below 0.85, it does not meet the goal.
```

```python
"""label-naive-bayes: Multinomial Naive Bayes on per-byte values with Laplace smoothing.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (fixed seeds), single thread, stdlib + numpy only.
Chooses smoothing alpha on the last 20% of train.in (tuning split), then trains on all train.
Weights format: magic 0x4E424159, d, C, alpha, log_prior[C], log_cond[d][256][C] (all float32)."""
import json, math, struct, sys

import numpy as np

SEED = 1
ALPHAS = [0.1, 0.5, 1.0, 2.0, 5.0]  # candidates for Laplace smoothing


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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # tuning split: last 20% in file order
    split = int(0.8 * n)
    X_train, X_tune = X_bytes[:split], X_bytes[split:]
    y_train, y_tune = y[:split], y[split:]

    def evaluate(alpha):
        # count on training portion
        class_count = np.zeros(C, dtype=np.int64)
        cond_count = np.zeros((d, 256, C), dtype=np.int64)
        for i in range(len(y_train)):
            c = y_train[i]
            class_count[c] += 1
            for j in range(d):
                v = X_train[i, j]
                cond_count[j, v, c] += 1
        # log probabilities with Laplace smoothing
        log_prior = np.log((class_count + 1) / (len(y_train) + C))
        log_cond = np.log((cond_count + alpha) / (class_count + 256 * alpha))  # shape (d,256,C)
        # predict on tune
        scores = log_prior + np.sum(log_cond[np.arange(d)[:, None], X_tune.T, :], axis=0).T  # (n_tune, C)
        pred = np.argmax(scores, axis=1)
        return np.mean(pred == y_tune)

    best_alpha = ALPHAS[0]
    best_acc = -1.0
    for a in ALPHAS:
        acc = evaluate(a)
        if acc > best_acc:
            best_acc = acc
            best_alpha = a

    # retrain on all data with best_alpha
    class_count = np.zeros(C, dtype=np.int64)
    cond_count = np.zeros((d, 256, C), dtype=np.int64)
    for i in range(n):
        c = y[i]
        class_count[c] += 1
        for j in range(d):
            v = X_bytes[i, j]
            cond_count[j, v, c] += 1

    log_prior = np.log((class_count + 1) / (n + C)).astype(np.float32)
    log_cond = np.log((cond_count + best_alpha) / (class_count + 256 * best_alpha)).astype(np.float32)

    # write weights
    magic = 0x4E424159  # "NAYB"
    out = struct.pack("<4i", magic, d, C, 0)  # last int unused placeholder
    out += struct.pack("<f", best_alpha)
    out += log_prior.tobytes()
    out += log_cond.tobytes()  # shape (d,256,C) contiguous
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-naive-bayes inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x4E424159) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || d < 1 || d > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    float alpha = *(float *)(hd + 4);
    const float *log_prior = (const float *)(hd + 5);
    const float *log_cond = log_prior + C;
    long expected = 20 + (long)C * 4 + (long)d * 256 * C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = log_prior[c];
        for (int j = 0; j < d; j++) {
            const float *lc = log_cond + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += lc[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```