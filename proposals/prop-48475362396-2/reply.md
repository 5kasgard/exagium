```hypothesis
Family: label-nb (Naive Bayes with Laplace smoothing on discrete feature values).
Why: The Adult data consists of 14 byte features (6 ordinal quantile bins, 8 categorical indices). Naive Bayes naturally models discrete distributions and is known to be strong on this dataset. It makes complementary errors to linear models (oracle gap 0.08), so it has a chance to exceed label-linear's 0.8524 accuracy. Inference requires only 14×2 table lookups and additions per item, which should match or beat label-linear's 719 Ir/item.
Failure signal: Dev accuracy < 0.85 or inference cost > label-linear.
```

```python
"""Naive Bayes for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (fixed seed), single-threaded, stdlib+numpy only.
Weights: magic 0x4E423031, d, C, V=256; float32 logprior[C], logprob[d][V][C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
ALPHA_GRID = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]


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
    V = 256

    # Load all training data
    X_bytes = b"".join(records(sys.argv[2]))
    y_bytes = b"".join(records(sys.argv[3]))
    n = len(X_bytes) // d
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(n, d)
    y = np.frombuffer(y_bytes, dtype=np.uint8)

    # Split: last 20% for tuning (in file order)
    split = int(n * 0.8)
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y[:split], y[split:]

    best_alpha = ALPHA_GRID[0]
    best_acc = -1.0

    for alpha in ALPHA_GRID:
        # Count on training split
        cnt = np.zeros((d, V, C), dtype=np.int64)
        cls_cnt = np.zeros(C, dtype=np.int64)
        for i in range(len(y_tr)):
            c = y_tr[i]
            cls_cnt[c] += 1
            for j in range(d):
                cnt[j, X_tr[i, j], c] += 1

        # Smoothed log probabilities
        logprior = np.log((cls_cnt + alpha) / (cls_cnt.sum() + alpha * C))
        logprob = np.zeros((d, V, C), dtype=np.float32)
        for j in range(d):
            for c in range(C):
                total = cnt[j, :, c].sum() + alpha * V
                logprob[j, :, c] = np.log((cnt[j, :, c] + alpha) / total)

        # Evaluate on validation split
        correct = 0
        for i in range(len(y_va)):
            scores = logprior.copy()
            for j in range(d):
                scores += logprob[j, X_va[i, j], :]
            pred = np.argmax(scores)
            if pred == y_va[i]:
                correct += 1
        acc = correct / len(y_va)
        if acc > best_acc:
            best_acc = acc
            best_alpha = alpha

    # Retrain on full data with best_alpha
    cnt = np.zeros((d, V, C), dtype=np.int64)
    cls_cnt = np.zeros(C, dtype=np.int64)
    for i in range(n):
        c = y[i]
        cls_cnt[c] += 1
        for j in range(d):
            cnt[j, X[i, j], c] += 1

    logprior = np.log((cls_cnt + best_alpha) / (cls_cnt.sum() + best_alpha * C))
    logprob = np.zeros((d, V, C), dtype=np.float32)
    for j in range(d):
        for c in range(C):
            total = cnt[j, :, c].sum() + best_alpha * V
            logprob[j, :, c] = np.log((cnt[j, :, c] + best_alpha) / total)

    # Write weights
    magic = 0x4E423031  # 'NB01'
    out = struct.pack("<4i", magic, d, C, V)
    out += logprior.astype("<f4").tobytes()
    out += logprob.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Naive Bayes inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte class index. */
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
    if (nw < 16 || hd[0] != 0x4E423031) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], V = hd[3];
    if (d != 14 || C != 2 || V != 256) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16L + 4L * C + 4L * d * V * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *logprior = (const float *)(hd + 4);
    const float *logprob = logprior + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float scores[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        scores[0] = logprior[0]; scores[1] = logprior[1];
        for (int j = 0; j < d; j++) {
            const float *lp = logprob + ((long)j * V + xi[j]) * C;
            scores[0] += lp[0]; scores[1] += lp[1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```