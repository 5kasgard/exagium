```hypothesis
Propose "label-booststumps": AdaBoost with decision stumps on raw byte features.
Adult's features are already discretized (ordinal: 255 quantile bins; categorical: category indices).
Stumps split ordinal features by threshold (<=) and categorical by equality (==), capturing non-linearities.
With 20–30 stumps we expect >0.8524 accuracy (label-linear) at ~500 Ir/item (few comparisons per stump).
If dev accuracy ≤0.8524 with ≤30 stumps, or inference cost exceeds label-linear, the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
N_STUMPS_GRID = [10, 20, 30, 40, 50]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def find_best_stump(X, y, w, types):
    """Return (feature, split_type, threshold, true_pred, error) for the best stump.
    split_type: 0 = ordinal (<= threshold), 1 = categorical (== value).
    true_pred: 1 means predict +1 when condition true, else -1.
    y in {-1, 1}, w >= 0, sum(w) = 1."""
    n, d = X.shape
    best_err = 1.0
    best = (0, 0, 0, 1)
    for j in range(d):
        vals = X[:, j]
        if types[j] == "ordinal":
            # 256 bins, thresholds 0..254
            bin_w = np.zeros(256, np.float64)
            bin_w_pos = np.zeros(256, np.float64)
            np.add.at(bin_w, vals, w)
            np.add.at(bin_w_pos, vals, w * (y == 1))
            cum_w = np.cumsum(bin_w)
            cum_w_pos = np.cumsum(bin_w_pos)
            total_w = cum_w[-1]
            total_w_pos = cum_w_pos[-1]
            # thresholds 0..254 (left includes bin t)
            left_w = cum_w[:-1]
            left_w_pos = cum_w_pos[:-1]
            left_w_neg = left_w - left_w_pos
            right_w = total_w - left_w
            right_w_pos = total_w_pos - left_w_pos
            right_w_neg = right_w - right_w_pos
            err1 = left_w_neg + right_w_pos   # true -> +1
            err2 = left_w_pos + right_w_neg   # true -> -1
            t1 = np.argmin(err1)
            t2 = np.argmin(err2)
            if err1[t1] < best_err:
                best_err = err1[t1]
                best = (j, 0, int(t1), 1)
            if err2[t2] < best_err:
                best_err = err2[t2]
                best = (j, 0, int(t2), 0)
        else:
            # categorical: split on equality to value v
            bin_w = np.zeros(256, np.float64)
            bin_w_pos = np.zeros(256, np.float64)
            np.add.at(bin_w, vals, w)
            np.add.at(bin_w_pos, vals, w * (y == 1))
            total_w = bin_w.sum()
            total_w_pos = bin_w_pos.sum()
            left_w = bin_w
            left_w_pos = bin_w_pos
            left_w_neg = left_w - left_w_pos
            right_w = total_w - left_w
            right_w_pos = total_w_pos - left_w_pos
            right_w_neg = right_w - right_w_pos
            err1 = left_w_neg + right_w_pos
            err2 = left_w_pos + right_w_neg
            v1 = np.argmin(err1)
            v2 = np.argmin(err2)
            if err1[v1] < best_err:
                best_err = err1[v1]
                best = (j, 1, int(v1), 1)
            if err2[v2] < best_err:
                best_err = err2[v2]
                best = (j, 1, int(v2), 0)
    return best + (best_err,)

def train_adaboost(X, y, types, n_stumps):
    n = X.shape[0]
    w = np.ones(n, np.float64) / n
    y_pm = 2 * y - 1  # {0,1} -> {-1,1}
    stumps = []
    for _ in range(n_stumps):
        feat, stype, thresh, true_pred, err = find_best_stump(X, y_pm, w, types)
        if err >= 0.5:
            # no better than random; use a dummy stump with alpha=0
            stumps.append((feat, stype, thresh, true_pred, 0.0))
            continue
        err = max(err, 1e-10)
        err = min(err, 1 - 1e-10)
        alpha = 0.5 * math.log((1 - err) / err)
        # compute predictions
        vals = X[:, feat]
        if stype == 0:
            cond = vals <= thresh
        else:
            cond = vals == thresh
        pred = np.where(cond, 1 if true_pred else -1, -1 if true_pred else 1)
        w *= np.exp(-alpha * y_pm * pred)
        w /= w.sum()
        stumps.append((feat, stype, thresh, true_pred, float(alpha)))
    return stumps

def predict_adaboost(X, stumps):
    n = X.shape[0]
    scores = np.zeros(n, np.float32)
    for feat, stype, thresh, true_pred, alpha in stumps:
        if alpha == 0.0:
            continue
        vals = X[:, feat]
        if stype == 0:
            cond = vals <= thresh
        else:
            cond = vals == thresh
        pred = np.where(cond, 1.0 if true_pred else -1.0, -1.0 if true_pred else 1.0)
        scores += alpha * pred
    return (scores > 0).astype(np.int64)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    types = card["input"]["types"]
    n = X.shape[0]
    # tuning split: last 20% in file order
    split = int(0.8 * n)
    idx_train = np.arange(split)
    idx_tune = np.arange(split, n)
    X_train, y_train = X[idx_train], y[idx_train]
    X_tune, y_tune = X[idx_tune], y[idx_tune]

    best_acc = -1.0
    best_stumps = None
    best_n = N_STUMPS_GRID[0]
    for n_stumps in N_STUMPS_GRID:
        stumps = train_adaboost(X_train, y_train, types, n_stumps)
        y_pred = predict_adaboost(X_tune, stumps)
        acc = (y_pred == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_stumps = stumps
            best_n = n_stumps

    # retrain on all data with best_n
    final_stumps = train_adaboost(X, y, types, best_n)

    # write weights.bin
    # header: magic(4), n_stumps(4), d(4), C(4) = 16 bytes
    # each stump: feature(1), split_type(1), threshold(1), true_pred(1), alpha(4) = 8 bytes
    magic = 0x41444142  # 'ADAB'
    d = X.shape[1]
    C = card["classes"]
    n_stumps = len(final_stumps)
    header = struct.pack("<4I", magic, n_stumps, d, C)
    body = bytearray()
    for feat, stype, thresh, true_pred, alpha in final_stumps:
        body += struct.pack("<4Bf", feat, stype, thresh, true_pred, alpha)
    open(sys.argv[4], "wb").write(header + body)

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

typedef struct {
    uint8_t feature;
    uint8_t split_type;
    uint8_t threshold;
    uint8_t true_pred;
    float alpha;
} Stump;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x41444142) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint32_t n_stumps = hdr[1], d = hdr[2], C = hdr[3];
    if (C != 2) { fprintf(stderr, "only binary supported\n"); return 3; }
    size_t expected = 16 + n_stumps * sizeof(Stump);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    Stump *stumps = (Stump *)(wb + 16);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        float score = 0.0f;
        for (uint32_t s = 0; s < n_stumps; s++) {
            Stump *st = &stumps[s];
            if (st->alpha == 0.0f) continue;
            uint8_t val = xi[st->feature];
            int cond = (st->split_type == 0) ? (val <= st->threshold) : (val == st->threshold);
            float pred = cond ? (st->true_pred ? 1.0f : -1.0f) : (st->true_pred ? -1.0f : 1.0f);
            score += st->alpha * pred;
        }
        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```