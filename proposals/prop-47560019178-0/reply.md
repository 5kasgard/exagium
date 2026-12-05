```hypothesis
Family: label-nb (Multinomial Naive Bayes with per-pixel categorical likelihoods).
Why: Optdigits pixels are ordinal 0..16; treating each as a 17-value categorical feature fits the
generative NB assumption well. NB trains in one pass, is extremely fast at inference (only 64*10
log-prob lookups + adds per item), and often beats linear logistic regression on small
image datasets. We tune Laplace smoothing on the last 20% of train.in.
Failure signal: If dev accuracy stays below label-linear's 0.9613, the independence assumption
is too strong for this task.
```
```python
"""label-nb: Multinomial Naive Bayes for fixed-size byte items (ordinal 0..16).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys
import numpy as np

SEED = 1
ALPHA_CANDIDATES = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0]  # Laplace smoothing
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 10 and V == 17

    # split: last 20% for tuning
    split = int(n * 0.8)
    X_tr, y_tr = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    best_alpha, best_acc = None, -1.0
    for alpha in ALPHA_CANDIDATES:
        # class counts
        class_counts = np.bincount(y_tr, minlength=C).astype(np.float64)
        log_prior = np.log(class_counts / class_counts.sum())
        # feature likelihoods: [C, d, V]
        feat_counts = np.zeros((C, d, V), dtype=np.float64)
        for c in range(C):
            mask = (y_tr == c)
            if mask.any():
                for j in range(d):
                    vals = X_tr[mask, j]
                    np.add.at(feat_counts[c, j], vals, 1)
        # smooth and log
        feat_probs = (feat_counts + alpha) / (feat_counts.sum(axis=2, keepdims=True) + alpha * V)
        log_lik = np.log(feat_probs)
        # evaluate on tuning
        scores = log_prior + np.sum(log_lik[np.arange(C)[:, None, None], np.arange(d)[None, :, None], X_tune.T[None, :, :]], axis=1)
        pred = np.argmax(scores, axis=0)
        acc = (pred == y_tune).mean()
        if acc > best_acc:
            best_acc, best_alpha = acc, alpha

    # retrain on all data with best_alpha
    class_counts = np.bincount(y, minlength=C).astype(np.float64)
    log_prior = np.log(class_counts / class_counts.sum())
    feat_counts = np.zeros((C, d, V), dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        if mask.any():
            for j in range(d):
                vals = X[mask, j]
                np.add.at(feat_counts[c, j], vals, 1)
    feat_probs = (feat_counts + best_alpha) / (feat_counts.sum(axis=2, keepdims=True) + best_alpha * V)
    log_lik = np.log(feat_probs).astype(np.float32)
    log_prior = log_prior.astype(np.float32)

    # write weights: magic, C, d, V, alpha, log_prior[C], log_lik[C*d*V]
    magic = 0x4E424159  # "NBAY"
    out = struct.pack("<5i", magic, C, d, V, int(best_alpha * 1000))  # store alpha*1000 as int
    out += log_prior.tobytes()
    out += log_lik.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-nb inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (pixels 0..16). Output: 1 byte class.
 * Weights format: int32 magic(0x4E424159), C, d, V, alpha_x1000;
 * float32 log_prior[C]; float32 log_lik[C][d][V] (row-major). */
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
    if (nw < 20 || hd[0] != 0x4E424159) { fprintf(stderr, "bad weights\n"); return 3; }
    int C = hd[1], d = hd[2], V = hd[3];
    if (C != 10 || d != 64 || V != 17) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20 + (long)C * 4 + (long)C * d * V * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *log_prior = (const float *)(hd + 5);
    const float *log_lik = log_prior + C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float scores[10];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = log_prior[c];
        for (int j = 0; j < d; j++) {
            int v = xi[j] < V ? xi[j] : V - 1;  // clamp just in case
            for (int c = 0; c < C; c++) scores[c] += log_lik[((long)c * d + j) * V + v];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```