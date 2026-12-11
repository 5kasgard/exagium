```hypothesis
Family: label-stumpboost (gradient boosting with decision stumps on encoded features).
Why: The Adult dataset has non-linear feature interactions that a linear model misses. Stumps capture these cheaply: each stump is one threshold comparison, so inference is a few hundred simple ops. Boosting 50 stumps on the same one-hot/ordinal encoding as label-linear should exceed its 0.8524 accuracy while staying far below label-gbdt's 7570 Ir/item. If dev accuracy ≤ 0.8524 or Ir/item > 2500, the family does not meet its goal.
```
```python
"""label-stumpboost: gradient boosting with decision stumps on one-hot/ordinal encoded features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights format (little-endian):
  uint32 magic=0x53544D50 ('STMP'), uint32 version=1
  int32 d=14, int32 D (encoded dim), int32 M (num stumps), int32 C=2
  float32 initial_bias, float32 learning_rate
  For each of d columns:
    uint8 type (0=ordinal, 1=categorical)
    if ordinal: float32 mean, float32 std
    if categorical: uint16 K (num categories incl. unseen), then 256 uint8 lookup[byte->onehot index]
  For each stump (M times):
    int32 feature_index (0..D-1), float32 threshold, float32 left_value, float32 right_value
"""
import json, math, struct, sys
import numpy as np

SEED = 1
MAX_STUMPS = 100
LR_GRID = [0.01, 0.05, 0.1, 0.2]
M_GRID = [10, 20, 30, 40, 50, 60, 80, 100]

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
    n = X.shape[0]
    types = card["input"]["types"]
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2

    # Build encoding
    col_info = []  # list of dicts per column
    feature_col = []  # size D: which column each encoded feature belongs to
    feature_offset = []  # size D: offset within column (for categorical: one-hot index)
    D = 0
    for j, t in enumerate(types):
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            col_info.append({"type": 0, "mean": mu, "std": sd})
            feature_col.append(j)
            feature_offset.append(0)
            D += 1
        else:
            vals = np.unique(X[:, j])
            K = len(vals) + 1  # +1 for unseen (255)
            lut = np.full(256, K - 1, dtype=np.uint8)
            lut[vals] = np.arange(len(vals), dtype=np.uint8)
            col_info.append({"type": 1, "K": K, "lut": lut})
            for idx in range(K):
                feature_col.append(j)
                feature_offset.append(idx)
            D += K

    # Encode full matrix Z (n, D) float32
    Z = np.zeros((n, D), dtype=np.float32)
    for j in range(d):
        info = col_info[j]
        if info["type"] == 0:
            fid = feature_col.index(j)  # only one per ordinal column
            Z[:, fid] = (X[:, j].astype(np.float32) - info["mean"]) / info["std"]
        else:
            K = info["K"]
            lut = info["lut"]
            base = D - K  # WRONG: need cumulative. Let's compute base properly.
    # Recompute base per column
    base = 0
    for j in range(d):
        info = col_info[j]
        if info["type"] == 0:
            Z[:, base] = (X[:, j].astype(np.float32) - info["mean"]) / info["std"]
            base += 1
        else:
            K = info["K"]
            lut = info["lut"]
            idx = lut[X[:, j]]
            Z[np.arange(n), base + idx] = 1.0
            base += K
    assert base == D

    # Split tuning (last 20%)
    tune_start = int(n * 0.8)
    X_tr, X_te = Z[:tune_start], Z[tune_start:]
    y_tr, y_te = y[:tune_start], y[tune_start:]

    # Initial bias = log(p/(1-p))
    p = y_tr.mean()
    init_bias = math.log(p / (1 - p)) if 0 < p < 1 else 0.0

    # Grid search on tuning set
    best_acc, best_M, best_lr = -1, 10, 0.1
    rng = np.random.default_rng(SEED)
    for M in M_GRID:
        for lr in LR_GRID:
            # Train on full training set (we'll retrain later with best params)
            # For grid search, train on train split only
            F = np.full(len(y_tr), init_bias, dtype=np.float32)
            stumps = []
            for _ in range(M):
                # Negative gradient for logistic loss: y - sigmoid(F)
                p_pred = 1 / (1 + np.exp(-F))
                resid = y_tr - p_pred  # shape (n_tr,)
                # Find best stump: feature f, threshold t
                best_loss = float('inf')
                best_f = 0
                best_thr = 0.0
                best_left = 0.0
                best_right = 0.0
                for f in range(D):
                    vals = X_tr[:, f]
                    # Candidate thresholds: midpoints between unique sorted values
                    uniq = np.unique(vals)
                    if len(uniq) <= 1:
                        continue
                    thrs = (uniq[:-1] + uniq[1:]) * 0.5
                    # Vectorized evaluation of all thresholds for this feature
                    # For each threshold, compute left/right means and squared error
                    # We'll do a loop over thresholds (D is small, uniq per feature small)
                    for thr in thrs:
                        left_mask = vals <= thr
                        right_mask = ~left_mask
                        if left_mask.sum() == 0 or right_mask.sum() == 0:
                            continue
                        left_val = resid[left_mask].mean()
                        right_val = resid[right_mask].mean()
                        pred = np.where(left_mask, left_val, right_val)
                        loss = np.mean((resid - pred) ** 2)
                        if loss < best_loss:
                            best_loss = loss
                            best_f = f
                            best_thr = thr
                            best_left = left_val
                            best_right = right_val
                stumps.append((best_f, best_thr, best_left, best_right))
                # Update F
                f, thr, lv, rv = stumps[-1]
                mask = X_tr[:, f] <= thr
                F += lr * np.where(mask, lv, rv)
            # Evaluate on tuning
            p_te = 1 / (1 + np.exp(-F_te)) if False else None  # Need to compute on test
            # Actually compute predictions on tuning set
            F_te = np.full(len(y_te), init_bias, dtype=np.float32)
            for f, thr, lv, rv in stumps:
                mask = X_te[:, f] <= thr
                F_te += lr * np.where(mask, lv, rv)
            pred_te = (1 / (1 + np.exp(-F_te)) > 0.5).astype(np.int64)
            acc = (pred_te == y_te).mean()
            if acc > best_acc:
                best_acc, best_M, best_lr = acc, M, lr

    # Retrain on full data with best_M, best_lr
    F = np.full(n, init_bias, dtype=np.float32)
    stumps = []
    for _ in range(best_M):
        p_pred = 1 / (1 + np.exp(-F))
        resid = y - p_pred
        best_loss = float('inf')
        best_f = 0
        best_thr = 0.0
        best_left = 0.0
        best_right = 0.0
        for f in range(D):
            vals = Z[:, f]
            uniq = np.unique(vals)
            if len(uniq) <= 1:
                continue
            thrs = (uniq[:-1] + uniq[1:]) * 0.5
            for thr in thrs:
                left_mask = vals <= thr
                right_mask = ~left_mask
                if left_mask.sum() == 0 or right_mask.sum() == 0:
                    continue
                left_val = resid[left_mask].mean()
                right_val = resid[right_mask].mean()
                pred = np.where(left_mask, left_val, right_val)
                loss = np.mean((resid - pred) ** 2)
                if loss < best_loss:
                    best_loss = loss
                    best_f = f
                    best_thr = thr
                    best_left = left_val
                    best_right = right_val
        stumps.append((best_f, best_thr, best_left, best_right))
        f, thr, lv, rv = stumps[-1]
        mask = Z[:, f] <= thr
        F += best_lr * np.where(mask, lv, rv)

    # Write weights.bin
    magic = 0x53544D50  # 'STMP'
    version = 1
    out = bytearray()
    out += struct.pack("<IIiiiff", magic, version, d, D, best_M, C, init_bias, best_lr)
    for j in range(d):
        info = col_info[j]
        if info["type"] == 0:
            out += struct.pack("<Bff", 0, info["mean"], info["std"])
        else:
            K = info["K"]
            lut = info["lut"]
            out += struct.pack("<BH", 1, K)
            out += lut.tobytes()
    for f, thr, lv, rv in stumps:
        out += struct.pack("<ifff", f, thr, lv, rv)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-stumpboost inference: ./infer weights.bin in.rec N
 * Input record: 14 bytes. Output: 1 byte class (0/1). */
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
    if (nw < 36) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hd32 = (uint32_t *)wb;
    if (hd32[0] != 0x53544D50 || hd32[1] != 1) { fprintf(stderr, "bad magic/version\n"); return 3; }
    int32_t *hd = (int32_t *)(wb + 8);
    int d = hd[0], D = hd[1], M = hd[2], C = hd[3];
    if (d != 14 || C != 2 || M < 1 || M > 1000 || D < 1 || D > 1000) { fprintf(stderr, "bad header dims\n"); return 3; }
    float *hd_f = (float *)(hd + 4);
    float init_bias = hd_f[0], lr = hd_f[1];
    unsigned char *ptr = (unsigned char *)(hd_f + 2);

    // Column info arrays
    int col_type[14];       // 0 ordinal, 1 categorical
    float col_mean[14], col_std[14];
    int col_K[14];          // for categorical: number of categories (incl. unseen)
    unsigned char *col_lut[14]; // for categorical: 256-byte lookup
    int feat_col[D];        // feature index -> column
    int feat_offset[D];     // feature index -> offset within column (for categorical)

    int fidx = 0;
    for (int j = 0; j < d; j++) {
        if (ptr + 1 > wb + nw) { fprintf(stderr, "truncated col type\n"); return 3; }
        col_type[j] = *ptr++;
        if (col_type[j] == 0) { // ordinal
            if (ptr + 8 > wb + nw) { fprintf(stderr, "truncated ordinal params\n"); return 3; }
            col_mean[j] = *(float *)ptr; ptr += 4;
            col_std[j] = *(float *)ptr; ptr += 4;
            feat_col[fidx] = j;
            feat_offset[fidx] = 0;
            fidx++;
        } else { // categorical
            if (ptr + 2 > wb + nw) { fprintf(stderr, "truncated cat K\n"); return 3; }
            col_K[j] = *(uint16_t *)ptr; ptr += 2;
            if (ptr + 256 > wb + nw) { fprintf(stderr, "truncated cat lut\n"); return 3; }
            col_lut[j] = ptr; ptr += 256;
            for (int k = 0; k < col_K[j]; k++) {
                feat_col[fidx] = j;
                feat_offset[fidx] = k;
                fidx++;
            }
        }
    }
    if (fidx != D) { fprintf(stderr, "feature count mismatch\n"); return 3; }

    // Stumps
    struct Stump { int32_t fid; float thr, lv, rv; };
    struct Stump *stumps = (struct Stump *)ptr;
    size_t expected_stump_bytes = (size_t)M * sizeof(struct Stump);
    if (ptr + expected_stump_bytes != wb + nw) { fprintf(stderr, "weights size mismatch\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float score = init_bias;
        for (int m = 0; m < M; m++) {
            int fid = stumps[m].fid;
            int col = feat_col[fid];
            int off = feat_offset[fid];
            float val;
            if (col_type[col] == 0) {
                val = (xi[col] - col_mean[col]) / col_std[col];
            } else {
                int idx = col_lut[col][xi[col]];
                val = (idx == off) ? 1.0f : 0.0f;
            }
            score += lr * (val <= stumps[m].thr ? stumps[m].lv : stumps[m].rv);
        }
        float prob = 1.0f / (1.0f + expf(-score));
        unsigned char cls = (prob > 0.5f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```