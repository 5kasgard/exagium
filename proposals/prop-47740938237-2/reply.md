```hypothesis
AdaBoost with decision stumps on raw byte features: ordinal splits use ≤ threshold, categorical use == value.
Captures non-linear feature interactions while inference stays at ~14·T simple integer comparisons (T = #stumps).
If dev accuracy ≤ 0.8524 (label-linear) or instructions/item ≥ 719 (label-linear), the hypothesis fails.
```
```python
"""AdaBoost with decision stumps for tabular byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
CANDIDATE_STUMPS = [10, 20, 30, 40, 50, 100]  # tuned on last 20% of train.in


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def best_stump(X, y_bin, w, types):
    """Return (feature, value, is_cat, left_pred, right_pred, error) for the best stump."""
    n, d = X.shape
    best_err = 1.0
    best = None
    for j in range(d):
        col = X[:, j]
        is_cat = (types[j] == "categorical")
        # accumulate weighted pos/neg per byte value
        pos = np.zeros(256, dtype=np.float64)
        neg = np.zeros(256, dtype=np.float64)
        for v in range(256):
            mask = (col == v)
            if not np.any(mask):
                continue
            pos[v] = w[mask & (y_bin == 1)].sum()
            neg[v] = w[mask & (y_bin == -1)].sum()
        total_pos, total_neg = pos.sum(), neg.sum()
        if is_cat:
            for v in range(256):
                if pos[v] + neg[v] == 0:
                    continue
                left_pos, left_neg = pos[v], neg[v]
                right_pos, right_neg = total_pos - left_pos, total_neg - left_neg
                left_pred = 1 if left_pos > left_neg else -1
                right_pred = 1 if right_pos > right_neg else -1
                err = (left_neg if left_pred == 1 else left_pos) + (right_neg if right_pred == 1 else right_pos)
                if err < best_err:
                    best_err = err
                    best = (j, v, 1, left_pred, right_pred)
        else:  # ordinal: try all thresholds 0..254
            cum_pos = np.cumsum(pos)
            cum_neg = np.cumsum(neg)
            for t in range(255):
                left_pos, left_neg = cum_pos[t], cum_neg[t]
                right_pos, right_neg = total_pos - left_pos, total_neg - left_neg
                if left_pos + left_neg == 0 or right_pos + right_neg == 0:
                    continue
                left_pred = 1 if left_pos > left_neg else -1
                right_pred = 1 if right_pos > right_neg else -1
                err = (left_neg if left_pred == 1 else left_pos) + (right_neg if right_pred == 1 else right_pos)
                if err < best_err:
                    best_err = err
                    best = (j, t, 0, left_pred, right_pred)
    if best is None:
        return None
    return best + (best_err,)


def adaboost_train(X, y, types, n_stumps, rng):
    n = X.shape[0]
    y_bin = np.where(y == 1, 1, -1).astype(np.int8)
    w = np.full(n, 1.0 / n, dtype=np.float64)
    stumps = []
    for _ in range(n_stumps):
        res = best_stump(X, y_bin, w, types)
        if res is None:
            break
        feat, val, is_cat, left_pred, right_pred, err = res
        if err >= 0.5:
            break
        alpha = 0.5 * math.log((1.0 - err) / max(err, 1e-12))
        # compute predictions for all samples
        col = X[:, feat]
        if is_cat:
            pred = np.where(col == val, left_pred, right_pred)
        else:
            pred = np.where(col <= val, left_pred, right_pred)
        w *= np.exp(-alpha * y_bin * pred)
        w /= w.sum()
        stumps.append((feat, val, is_cat, left_pred, right_pred, alpha))
    return stumps


def accuracy(X, y, stumps, types):
    n = X.shape[0]
    scores = np.zeros(n, dtype=np.float64)
    for feat, val, is_cat, left_pred, right_pred, alpha in stumps:
        col = X[:, feat]
        if is_cat:
            pred = np.where(col == val, left_pred, right_pred)
        else:
            pred = np.where(col <= val, left_pred, right_pred)
        scores += alpha * pred
    y_pred = (scores > 0).astype(np.int64)
    return (y_pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    types = card["input"]["types"]
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # split: last 20% for tuning (file order)
    n = X_all.shape[0]
    split = int(0.8 * n)
    X_train, X_tune = X_all[:split], X_all[split:]
    y_train, y_tune = y_all[:split], y_all[split:]

    rng = np.random.default_rng(SEED)
    best_stumps, best_acc = None, -1.0
    for T in CANDIDATE_STUMPS:
        stumps = adaboost_train(X_train, y_train, types, T, rng)
        acc = accuracy(X_tune, y_tune, stumps, types)
        if acc > best_acc:
            best_acc, best_stumps = acc, stumps

    # retrain on full data with best T
    final_stumps = adaboost_train(X_all, y_all, types, len(best_stumps), rng)

    # write weights.bin
    # magic 0x424F4F53 ("BOOS"), n_stumps (int32), 14 feature types (0=ordinal,1=categorical),
    # then per stump: feat(uint8), val(uint8), is_cat(uint8), left_pred(int8), right_pred(int8), alpha(float32)
    type_bytes = bytes(1 if t == "categorical" else 0 for t in types)
    n_stumps = len(final_stumps)
    out = struct.pack("<Ii14s", 0x424F4F53, n_stumps, type_bytes)
    for feat, val, is_cat, left_pred, right_pred, alpha in final_stumps:
        out += struct.pack("<BBBbbf", feat, val, is_cat, left_pred, right_pred, alpha)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* AdaBoost decision-stump inference for tabular byte features.
 * ./infer weights.bin in.rec N
 * Each input record = 14 bytes; output = 1 byte class (0/1). */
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
    if (nw < 4 + 4 + 14) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x424F4F53) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t n_stumps = *(int32_t *)(wb + 4);
    const unsigned char *types = wb + 8;
    const unsigned char *stumps = wb + 8 + 14;
    size_t expected = 8 + 14 + (size_t)n_stumps * (1 + 1 + 1 + 1 + 1 + 4);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 14) { fprintf(stderr, "item %ld is %u bytes, not 14\n", i, k); return 3; }
        float score = 0.0f;
        for (int s = 0; s < n_stumps; s++) {
            const unsigned char *st = stumps + s * 9;
            int feat = st[0];
            int val  = st[1];
            int is_cat = st[2];
            int left_pred  = (int8_t)st[3];
            int right_pred = (int8_t)st[4];
            float alpha = *(const float *)(st + 5);
            int cond = is_cat ? (xi[feat] == val) : (xi[feat] <= val);
            score += alpha * (cond ? left_pred : right_pred);
        }
        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```