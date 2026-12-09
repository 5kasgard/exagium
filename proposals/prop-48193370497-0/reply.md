```hypothesis
Family: label-adaboost (AdaBoost with decision stumps, SAMME multi-class).
Why: Decision stumps on raw 0..16 pixels are extremely fast to evaluate (one integer compare per stump) and AdaBoost often matches trees on small tabular data. The 64 ordinal features have only 17 distinct values, so stump search is exact and deterministic via weighted prefix sums. No z-scoring needed at inference; thresholds stay in original pixel space.
Failure signal: Dev accuracy ≤ 0.961 (label-linear) or inference cost > 2× label-linear.
```
```python
import json, math, struct, sys
import numpy as np

# AdaBoost.SAMME with decision stumps on raw 0..16 pixels
SEED = 1
CANDIDATE_STUMPS = [50, 100, 200]  # tuned on last 20% of train.in

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_stumps(X, y, weights, n_classes):
    """Return (feat, thresh, left_cls, right_cls, alpha) for one stump."""
    n, d = X.shape
    total_w = weights.sum()
    best_err = 1.0
    best = None
    for j in range(d):
        # weighted class counts per pixel value 0..16
        cnt = np.zeros((17, n_classes), dtype=np.float64)
        np.add.at(cnt, (X[:, j], y), weights)
        prefix = cnt.cumsum(axis=0)
        # thresholds between v and v+1  ->  t = v + 0.5
        for v in range(16):
            left = prefix[v]
            right = prefix[16] - left
            lc = left.argmax()
            rc = right.argmax()
            err = total_w - (left[lc] + right[rc])
            if err < best_err:
                best_err = err
                best = (j, v + 0.5, lc, rc)
    if best is None or best_err >= 1.0 - 1.0 / n_classes:
        return None
    j, th, lc, rc = best
    alpha = 0.5 * math.log((1.0 - best_err) / best_err) + math.log(n_classes - 1)
    return (j, th, lc, rc, alpha)

def adaboost_fit(X, y, n_stumps, n_classes):
    n = X.shape[0]
    w = np.full(n, 1.0 / n, dtype=np.float64)
    stumps = []
    for _ in range(n_stumps):
        stump = train_stumps(X, y, w, n_classes)
        if stump is None:
            break
        j, th, lc, rc, alpha = stump
        pred = np.where(X[:, j] < th, lc, rc)
        w *= np.exp(alpha * (pred != y))
        w /= w.sum()
        stumps.append((j, th, lc, rc, alpha))
    return stumps

def accuracy(X, y, stumps, n_classes):
    n = X.shape[0]
    scores = np.zeros((n, n_classes), dtype=np.float64)
    for j, th, lc, rc, alpha in stumps:
        pred = np.where(X[:, j] < th, lc, rc)
        scores[np.arange(n), pred] += alpha
    return (scores.argmax(axis=1) == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_classes = card["classes"]
    n = X.shape[0]
    tune_sz = n // 5
    tr_X, tu_X = X[:-tune_sz], X[-tune_sz:]
    tr_y, tu_y = y[:-tune_sz], y[-tune_sz:]

    # choose stumps on tuning split
    best_m, best_acc = CANDIDATE_STUMPS[0], -1.0
    for m in CANDIDATE_STUMPS:
        stumps = adaboost_fit(tr_X, tr_y, m, n_classes)
        acc = accuracy(tu_X, tu_y, stumps, n_classes)
        if acc > best_acc:
            best_acc, best_m = acc, m

    # final training on all data
    final_stumps = adaboost_fit(X, y, best_m, n_classes)

    # write weights.bin
    magic = 0x41444142  # 'ADAB'
    d = X.shape[1]
    out = struct.pack("<4I", magic, len(final_stumps), d, n_classes)
    for j, th, lc, rc, alpha in final_stumps:
        out += struct.pack("<BfBBf", j, th, lc, rc, alpha)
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x41444142) { fprintf(stderr, "bad magic\n"); return 3; }
    int nst = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    int d   = wb[8] | wb[9] << 8 | wb[10] << 16 | wb[11] << 24;
    int C   = wb[12] | wb[13] << 8 | wb[14] << 16 | wb[15] << 24;
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + nst * (1 + 4 + 1 + 1 + 4);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const unsigned char *p = wb + 16;
    uint8_t *feat = malloc(nst);
    float *thresh = malloc(nst * sizeof(float));
    uint8_t *lc = malloc(nst);
    uint8_t *rc = malloc(nst);
    float *alpha = malloc(nst * sizeof(float));
    for (int i = 0; i < nst; i++) {
        feat[i] = p[0];
        memcpy(&thresh[i], p + 1, 4);
        lc[i] = p[5];
        rc[i] = p[6];
        memcpy(&alpha[i], p + 7, 4);
        p += 11;
    }
    free(wb);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = calloc(C, sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(scores, 0, C * sizeof(float));
        for (int s = 0; s < nst; s++) {
            float val = xi[feat[s]];
            uint8_t cls = (val < thresh[s]) ? lc[s] : rc[s];
            scores[cls] += alpha[s];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```