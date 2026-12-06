```hypothesis
Family: label-ada (AdaBoost.SAMME with decision stumps). Optdigits pixels are ordinal 0–16; a stump on one pixel splits the space axis-aligned, capturing simple intensity thresholds. Boosting reweights hard examples and combines many stumps into a strong non-linear classifier. Inference is ~200 integer comparisons and additions per item, faster than a dense linear layer. If dev accuracy ≤ 0.9613 (label-linear) or CPU cost ≥ label-linear, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
N_STUMPS_CANDIDATES = [100, 200, 300]  # tuned on last 20% of train.in

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def fit_stump(X, y, w, C):
    """Find best decision stump (feature, threshold, class_left, class_right) minimizing weighted error."""
    n, d = X.shape
    best_err = 1.0
    best = (0, 0, 0, 0)
    # weights sum
    w_sum = w.sum()
    for j in range(d):
        # values are 0..16
        for th in range(1, 17):  # split: <= th vs > th
            mask = X[:, j] <= th
            # left side
            w_left = w[mask]
            if w_left.sum() > 0:
                # weighted class counts
                cls_left = np.bincount(y[mask], weights=w_left, minlength=C).argmax()
            else:
                cls_left = 0
            # right side
            w_right = w[~mask]
            if w_right.sum() > 0:
                cls_right = np.bincount(y[~mask], weights=w_right, minlength=C).argmax()
            else:
                cls_right = 0
            # predictions
            pred = np.where(mask, cls_left, cls_right)
            err = w[pred != y].sum() / w_sum
            if err < best_err:
                best_err = err
                best = (j, th, cls_left, cls_right)
    return best, best_err

def samme_train(X, y, C, T):
    n = X.shape[0]
    w = np.ones(n, dtype=np.float64) / n
    stumps = []  # each: (feature, th, cls_left, cls_right, alpha)
    for _ in range(T):
        (j, th, cls_left, cls_right), err = fit_stump(X, y, w, C)
        if err >= 1.0 - 1.0/C or err <= 0.0:
            # cannot improve or perfect
            alpha = 10.0 if err == 0.0 else 0.0
            stumps.append((j, th, cls_left, cls_right, alpha))
            if err == 0.0:
                break
            continue
        alpha = math.log((1.0 - err) / err) + math.log(C - 1)
        stumps.append((j, th, cls_left, cls_right, alpha))
        # update weights
        mask = X[:, j] <= th
        pred = np.where(mask, cls_left, cls_right)
        w[pred == y] *= math.exp(-alpha)
        w[pred != y] *= math.exp(alpha)
        w /= w.sum()
    return stumps

def predict_proba(X, stumps, C):
    n = X.shape[0]
    scores = np.zeros((n, C), dtype=np.float64)
    for (j, th, cls_left, cls_right, alpha) in stumps:
        mask = X[:, j] <= th
        scores[mask, cls_left] += alpha
        scores[~mask, cls_right] += alpha
    return scores.argmax(axis=1)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    # tuning split: last 20% in file order
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_va, y_va = X[split:], y[split:]

    best_stumps = None
    best_acc = -1.0
    for T in N_STUMPS_CANDIDATES:
        stumps = samme_train(X_tr, y_tr, C, T)
        pred = predict_proba(X_va, stumps, C)
        acc = (pred == y_va).mean()
        if acc > best_acc:
            best_acc = acc
            best_stumps = stumps
    # retrain on full data with best T (number of stumps in best_stumps)
    T_best = len(best_stumps)
    final_stumps = samme_train(X, y, C, T_best)

    # write weights.bin
    # header: magic, C, T, d
    magic = 0x41444142  # 'ADAB' in little-endian bytes
    d = X.shape[1]
    T = len(final_stumps)
    hdr = struct.pack("<4I", magic, C, T, d)
    body = bytearray()
    for (j, th, cls_left, cls_right, alpha) in final_stumps:
        body += struct.pack("<BBBBf", j, th, cls_left, cls_right, alpha)
    open(sys.argv[4], "wb").write(hdr + body)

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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x41444142) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint32_t C = hd[1], T = hd[2], d = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights header\n"); return 3; }
    size_t expected = 16 + T * (4 + 4);  // 4 bytes for BBBB + 4 for float
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const unsigned char *stumps = (const unsigned char *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *scores = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        memset(scores, 0, C * sizeof(float));
        for (uint32_t t = 0; t < T; t++) {
            const unsigned char *st = stumps + t * 8;
            uint8_t feat = st[0];
            uint8_t th   = st[1];
            uint8_t cl   = st[2];
            uint8_t cr   = st[3];
            float alpha;
            memcpy(&alpha, st + 4, 4);
            if (xi[feat] <= th) scores[cl] += alpha;
            else scores[cr] += alpha;
        }
        unsigned char best = 0;
        for (uint32_t c = 1; c < C; c++) if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    free(scores);
    return 0;
}
```