```hypothesis
Family: label-boost (AdaBoost.SAMME with decision stumps on ordinal pixels).
Why: Optdigits has 64 ordinal features (0..16) and 10 classes; decision stumps are extremely fast weak learners
(one threshold comparison per feature) and SAMME combines them into a strong multiclass classifier.
Boosting typically beats linear models on this task (GBDT reaches 0.979) while keeping inference cost
near-linear: T stumps × 1 comparison + 1 float add. We tune T on the last 20% of train, then retrain on all.
Failure signal: dev accuracy < 0.965 or inference cost > 10k Ir/item.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
T_CANDIDATES = [10, 20, 50, 100, 150, 200, 300]
MAX_T = max(T_CANDIDATES)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def train_adaboost(X, y, K, max_T):
    """Returns list of stumps (feat, thresh, cl, cr, alpha) length max_T."""
    n, d = X.shape
    w = np.ones(n, dtype=np.float64) / n
    stumps = []
    total_w = 1.0

    for _ in range(max_T):
        best_err = 1.0
        best_j = 0
        best_thresh = 0
        best_cl = 0
        best_cr = 0

        for j in range(d):
            # Weighted class counts per pixel value (0..16)
            counts = np.zeros((17, K), dtype=np.float64)
            for c in range(K):
                mask = (y == c)
                if mask.any():
                    counts[:, c] = np.bincount(X[mask, j], weights=w[mask], minlength=17)

            cum = np.cumsum(counts, axis=0)          # cum[t] = sum_{v<=t}
            right_tot = cum[16]                       # total per class
            left_tot = cum[:16]                       # for thresholds 0..15
            right_tot_thresh = right_tot - left_tot    # per class for right side

            left_w = left_tot.sum(axis=1)             # scalar per threshold
            right_w = right_tot_thresh.sum(axis=1)

            # Skip degenerate splits
            valid = (left_w > 0) & (right_w > 0)
            if not valid.any():
                continue

            cl = np.argmax(left_tot, axis=1)
            cr = np.argmax(right_tot_thresh, axis=1)
            err = (left_w - left_tot[np.arange(16), cl]) + (right_w - right_tot_thresh[np.arange(16), cr])
            err[~valid] = 1.0

            t = np.argmin(err)
            if err[t] < best_err:
                best_err = err[t]
                best_j = j
                best_thresh = t
                best_cl = cl[t]
                best_cr = cr[t]

        if best_err >= 0.5 or best_err <= 0:
            stumps.append((best_j, best_thresh, best_cl, best_cr, 0.0))
            continue

        alpha = math.log((1.0 - best_err) / best_err) + math.log(K - 1)

        pred = np.where(X[:, best_j] <= best_thresh, best_cl, best_cr)
        w *= np.exp(alpha * (pred != y))
        w_sum = w.sum()
        if w_sum == 0:
            w = np.ones(n, dtype=np.float64) / n
        else:
            w /= w_sum

        stumps.append((int(best_j), int(best_thresh), int(best_cl), int(best_cr), float(alpha)))

    return stumps


def evaluate(X, y, stumps, K):
    n = X.shape[0]
    scores = np.zeros((n, K), dtype=np.float64)
    for (j, thresh, cl, cr, alpha) in stumps:
        if alpha == 0.0:
            continue
        left = X[:, j] <= thresh
        scores[left, cl] += alpha
        scores[~left, cr] += alpha
    pred = np.argmax(scores, axis=1)
    return (pred == y).mean()


def save_weights(path, stumps, d, K, T):
    # Magic 0x424F4F53 ("BOOS"), then T, d, K, then T*(uint8,uint8,uint8,uint8,float32)
    out = struct.pack("<4i", 0x424F4F53, T, d, K)
    for (j, thresh, cl, cr, alpha) in stumps:
        out += struct.pack("<BBBBf", j, thresh, cl, cr, alpha)
    open(path, "wb").write(out)


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_all.shape
    K = card["classes"]

    # Tuning split: last 20%
    n_tune = n // 5
    X_train, X_tune = X_all[:-n_tune], X_all[-n_tune:]
    y_train, y_tune = y_all[:-n_tune], y_all[-n_tune:]

    # Train once on training split up to MAX_T
    stumps_all = train_adaboost(X_train, y_train, K, MAX_T)

    # Select best T on tuning split
    best_T = T_CANDIDATES[0]
    best_acc = -1.0
    for T in T_CANDIDATES:
        acc = evaluate(X_tune, y_tune, stumps_all[:T], K)
        if acc > best_acc:
            best_acc = acc
            best_T = T

    # Retrain on all data with best_T
    stumps_final = train_adaboost(X_all, y_all, K, best_T)
    save_weights(sys.argv[4], stumps_final, d, K, best_T)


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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x424F4F53) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int T = hd[1], d = hd[2], K = hd[3];
    if (K < 1 || K > 256 || d != 64) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 16 + (long)T * 8;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * K);
    unsigned char *stumps = wb + 16;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(scores, 0, sizeof(float) * K);
        for (int t = 0; t < T; t++) {
            unsigned char *st = stumps + t * 8;
            uint8_t feat = st[0];
            uint8_t thresh = st[1];
            uint8_t cl = st[2];
            uint8_t cr = st[3];
            float alpha = *(float*)(st + 4);
            if (alpha == 0.0f) continue;
            if (xi[feat] <= thresh) scores[cl] += alpha;
            else scores[cr] += alpha;
        }
        unsigned char best = 0;
        for (int c = 1; c < K; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```