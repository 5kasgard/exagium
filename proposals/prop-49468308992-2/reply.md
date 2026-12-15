```hypothesis
We propose label-adaboost: AdaBoost with decision stumps (one-level trees) on the original 14 features. Since the features are already discretized (ordinal binned, categorical indexed), stumps can capture non-linear feature interactions and are known to perform well on tabular data like Adult. AdaBoost often outperforms linear models and is faster than GBT at inference (only T stumps). If dev accuracy is ≤ 0.8524 (label-linear) or inference cost is higher than label-linear, the hypothesis fails.
```

```python
"""AdaBoost with decision stumps for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Candidate T values to try on tuning split (last 20% of train.in)
T_CANDIDATES = [10, 20, 50, 100, 200, 500]
MAGIC = 0x41444142  # 'ADAB' in little endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_adaboost(X, y, types, T):
    """Train AdaBoost with decision stumps.
    X: (n, d) uint8, y: (n,) int64 in {0,1}, types: list of 'ordinal'/'categorical'.
    Returns list of stumps: each is (feat, is_ordinal, split_val, alpha, pred_true, pred_false)."""
    n, d = X.shape
    # Map labels to +1/-1
    y_bin = np.where(y == 0, -1.0, 1.0).astype(np.float64)
    weights = np.ones(n, dtype=np.float64) / n
    stumps = []
    rng = np.random.default_rng(SEED)

    for _ in range(T):
        # Normalize weights
        weights /= weights.sum()
        total_pos = weights[y_bin == 1].sum()
        total_neg = weights[y_bin == -1].sum()

        best_err = 1.0
        best_stump = None

        for j in range(d):
            is_ord = (types[j] == "ordinal")
            vals = X[:, j]
            # Compute weighted sums per value (0..255)
            w_pos = np.zeros(256, dtype=np.float64)
            w_neg = np.zeros(256, dtype=np.float64)
            np.add.at(w_pos, vals[y_bin == 1], weights[y_bin == 1])
            np.add.at(w_neg, vals[y_bin == -1], weights[y_bin == -1])

            if is_ord:
                # Ordinal: threshold splits <= t for t in 0..254
                cum_pos = np.cumsum(w_pos)
                cum_neg = np.cumsum(w_neg)
                # left: <= t, right: > t
                left_pos = cum_pos[:-1]
                left_neg = cum_neg[:-1]
                right_pos = total_pos - left_pos
                right_neg = total_neg - left_neg

                # Best prediction for left/right
                pred_left = np.where(left_pos >= left_neg, 1.0, -1.0)
                pred_right = np.where(right_pos >= right_neg, 1.0, -1.0)
                err_left = np.where(pred_left == 1, left_neg, left_pos)
                err_right = np.where(pred_right == 1, right_neg, right_pos)
                err = err_left + err_right
                t_best = np.argmin(err)
                if err[t_best] < best_err:
                    best_err = err[t_best]
                    best_stump = (j, 1, t_best,  # is_ordinal=1
                                  pred_left[t_best], pred_right[t_best])
            else:
                # Categorical: equality splits == v
                pred_left = np.where(w_pos >= w_neg, 1.0, -1.0)
                pred_right = np.where((total_pos - w_pos) >= (total_neg - w_neg), 1.0, -1.0)
                err_left = np.where(pred_left == 1, w_neg, w_pos)
                err_right = np.where(pred_right == 1, total_neg - w_neg, total_pos - w_pos)
                err = err_left + err_right
                v_best = np.argmin(err)
                if err[v_best] < best_err:
                    best_err = err[v_best]
                    best_stump = (j, 0, v_best,  # is_ordinal=0
                                  pred_left[v_best], pred_right[v_best])

        if best_stump is None or best_err >= 0.5:
            # No improvement, stop early
            break

        feat, is_ord, split_val, pred_true, pred_false = best_stump
        # Compute alpha
        if best_err <= 0:
            alpha = 10.0  # large weight
        else:
            alpha = 0.5 * math.log((1.0 - best_err) / best_err)

        stumps.append((feat, is_ord, split_val, alpha, pred_true, pred_false))

        # Update weights
        # Compute predictions for all samples
        vals = X[:, feat]
        if is_ord:
            pred = np.where(vals <= split_val, pred_true, pred_false)
        else:
            pred = np.where(vals == split_val, pred_true, pred_false)
        weights *= np.exp(-alpha * y_bin * pred)

    return stumps

def predict_adaboost(X, stumps):
    n = X.shape[0]
    scores = np.zeros(n, dtype=np.float64)
    for feat, is_ord, split_val, alpha, pred_true, pred_false in stumps:
        vals = X[:, feat]
        if is_ord:
            pred = np.where(vals <= split_val, pred_true, pred_false)
        else:
            pred = np.where(vals == split_val, pred_true, pred_false)
        scores += alpha * pred
    return (scores > 0).astype(np.int64)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    types = card["input"]["types"]
    n = X.shape[0]

    # Split: last 20% for tuning
    split_idx = int(n * 0.8)
    idx = np.arange(n)
    # No shuffling: file order
    train_idx, val_idx = idx[:split_idx], idx[split_idx:]
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    best_T = T_CANDIDATES[0]
    best_acc = -1.0
    for T in T_CANDIDATES:
        stumps = train_adaboost(X_train, y_train, types, T)
        y_pred = predict_adaboost(X_val, stumps)
        acc = (y_pred == y_val).mean()
        if acc > best_acc:
            best_acc = acc
            best_T = T

    # Retrain on full data with best_T
    stumps = train_adaboost(X, y, types, best_T)

    # Write weights.bin
    d = X.shape[1]
    T = len(stumps)
    # Header: magic, d, T
    out = struct.pack("<3I", MAGIC, d, T)
    for feat, is_ord, split_val, alpha, pred_true, pred_false in stumps:
        # feat: uint8, is_ord: uint8, split_val: uint8, alpha: float32, pred_true: int8, pred_false: int8
        out += struct.pack("<BBBfbb", feat, is_ord, split_val, alpha,
                           int(pred_true), int(pred_false))
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* AdaBoost with decision stumps for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the class index (0 or 1). */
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

typedef struct {
    uint8_t feat;
    uint8_t is_ord;
    uint8_t split_val;
    float alpha;
    int8_t pred_true;
    int8_t pred_false;
} Stump;

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x41444142) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1];
    int T = hdr[2];
    size_t expected = 12 + (size_t)T * sizeof(Stump);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    Stump *stumps = (Stump *)(wb + 12);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float score = 0.0f;
        for (int t = 0; t < T; t++) {
            Stump *s = &stumps[t];
            uint8_t v = xi[s->feat];
            int8_t pred;
            if (s->is_ord) {
                pred = (v <= s->split_val) ? s->pred_true : s->pred_false;
            } else {
                pred = (v == s->split_val) ? s->pred_true : s->pred_false;
            }
            score += s->alpha * (float)pred;
        }
        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```