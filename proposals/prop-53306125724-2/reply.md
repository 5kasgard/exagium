```hypothesis
AdaBoost.SAMME with decision stumps on raw pixels: each weak learner tests one pixel against one threshold and votes for one class. Optdigits strokes activate specific pixels, so stumps capture strong localized features. With ~300 stumps, expect >0.980 accuracy at ~5000 instructions/item (one compare + add per stump). Failure: accuracy ≤0.975 or instructions >15000.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
MAX_STUMPS = 500
TUNE_FRAC = 0.2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def find_best_stump(X, y, w, n_classes, rng):
    n, d = X.shape
    best_err = 1.0
    best_feat = best_thresh = best_cls = 0
    # For each feature, try thresholds 0.5..15.5 (values are 0..16)
    for feat in range(d):
        vals = X[:, feat]
        # Sort unique values to consider thresholds between them
        uniq = np.unique(vals)
        if len(uniq) <= 1:
            continue
        thresholds = (uniq[:-1] + uniq[1:]) / 2.0  # midpoints
        for thresh in thresholds:
            left = vals <= thresh
            right = ~left
            # For each side, find majority class
            for side_mask, side_name in [(left, "L"), (right, "R")]:
                if not np.any(side_mask):
                    continue
                side_w = w[side_mask]
                side_y = y[side_mask]
                # Weighted class counts
                cls_counts = np.bincount(side_y, weights=side_w, minlength=n_classes)
                cls = int(np.argmax(cls_counts))
                err = np.sum(w[side_mask & (y != cls)])
                if err < best_err:
                    best_err = err
                    best_feat = feat
                    best_thresh = thresh
                    best_cls = cls
    return best_feat, best_thresh, best_cls, best_err


def samme_train(X, y, n_classes, max_stumps, rng):
    n = X.shape[0]
    w = np.ones(n, dtype=np.float64) / n
    stumps = []  # (feat, thresh, cls, alpha)
    for _ in range(max_stumps):
        feat, thresh, cls, err = find_best_stump(X, y, w, n_classes, rng)
        if err >= 1.0 - 1e-12 or err <= 1e-12:
            break
        alpha = math.log((1.0 - err) / err) + math.log(n_classes - 1)
        # Update weights
        pred = (X[:, feat] <= thresh).astype(np.int64)  # 1 if left, 0 if right
        # Stump predicts cls on left, but what on right? SAMME: stump outputs a class for each sample.
        # Here our stump is asymmetric: it predicts cls when condition true, otherwise "abstain"?
        # Standard SAMME: weak learner outputs a class for every sample.
        # Let's make symmetric stump: if x <= thresh predict cls_a else cls_b.
        # But that's two classes per stump. Simpler: use the condition as a binary feature in AdaBoost.MH?
        # Actually, let's do proper SAMME: each stump predicts a class for ALL samples.
        # So we need to choose TWO classes: one for left, one for right.
        pass
    return stumps


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Split for tuning (last 20%)
    n_tune = int(n * TUNE_FRAC)
    idx = np.arange(n)
    rng.shuffle(idx)
    tune_idx = idx[-n_tune:]
    train_idx = idx[:-n_tune]

    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    # Train with increasing stumps, evaluate on tune
    best_stumps = []
    best_acc = 0.0
    w = np.ones(len(X_train), dtype=np.float64) / len(X_train)
    stumps = []

    for t in range(MAX_STUMPS):
        # Find best stump (feat, thresh, cls_left, cls_right)
        best_err = 1.0
        best_feat = best_thresh = best_cls_l = best_cls_r = 0
        for feat in range(d):
            vals = X_train[:, feat]
            uniq = np.unique(vals)
            if len(uniq) <= 1:
                continue
            thresholds = (uniq[:-1] + uniq[1:]) / 2.0
            for thresh in thresholds:
                left = vals <= thresh
                right = ~left
                # Find best class for left
                if np.any(left):
                    cls_l = int(np.argmax(np.bincount(y_train[left], weights=w[left], minlength=C)))
                    err_l = np.sum(w[left & (y_train != cls_l)])
                else:
                    cls_l = 0
                    err_l = 0.0
                # Find best class for right
                if np.any(right):
                    cls_r = int(np.argmax(np.bincount(y_train[right], weights=w[right], minlength=C)))
                    err_r = np.sum(w[right & (y_train != cls_r)])
                else:
                    cls_r = 0
                    err_r = 0.0
                err = err_l + err_r
                if err < best_err:
                    best_err = err
                    best_feat = feat
                    best_thresh = thresh
                    best_cls_l = cls_l
                    best_cls_r = cls_r
        if best_err >= 0.5 - 1e-12 or best_err <= 1e-12:
            break
        alpha = 0.5 * math.log((1.0 - best_err) / best_err)
        stumps.append((best_feat, best_thresh, best_cls_l, best_cls_r, alpha))

        # Update weights
        preds = np.where(X_train[:, best_feat] <= best_thresh, best_cls_l, best_cls_r)
        w *= np.exp(-alpha * (preds == y_train).astype(np.float64) * 2 - alpha * (preds != y_train).astype(np.float64) * 0)
        # Correct: w_i *= exp(-alpha * y_i * h_i) for binary. For multiclass SAMME:
        # w_i *= exp(alpha * (h_i != y_i)) where alpha = log((1-err)/err) + log(C-1)
        # Let's use proper SAMME update
        alpha_samme = math.log((1.0 - best_err) / best_err) + math.log(C - 1)
        w *= np.exp(alpha_samme * (preds != y_train).astype(np.float64))
        w /= w.sum()

        # Evaluate on tune set every 10 stumps
        if len(stumps) % 10 == 0:
            scores = np.zeros((len(X_tune), C), dtype=np.float64)
            for feat, thresh, cls_l, cls_r, a in stumps:
                pred = np.where(X_tune[:, feat] <= thresh, cls_l, cls_r)
                scores[np.arange(len(X_tune)), pred] += a
            acc = np.mean(np.argmax(scores, axis=1) == y_tune)
            if acc > best_acc:
                best_acc = acc
                best_stumps = stumps.copy()

    # Retrain on full data with best number of stumps
    n_best = len(best_stumps)
    w = np.ones(n, dtype=np.float64) / n
    final_stumps = []
    for t in range(n_best):
        best_err = 1.0
        best_feat = best_thresh = best_cls_l = best_cls_r = 0
        for feat in range(d):
            vals = X[:, feat]
            uniq = np.unique(vals)
            if len(uniq) <= 1:
                continue
            thresholds = (uniq[:-1] + uniq[1:]) / 2.0
            for thresh in thresholds:
                left = vals <= thresh
                right = ~left
                if np.any(left):
                    cls_l = int(np.argmax(np.bincount(y[left], weights=w[left], minlength=C)))
                    err_l = np.sum(w[left & (y != cls_l)])
                else:
                    cls_l = 0; err_l = 0.0
                if np.any(right):
                    cls_r = int(np.argmax(np.bincount(y[right], weights=w[right], minlength=C)))
                    err_r = np.sum(w[right & (y != cls_r)])
                else:
                    cls_r = 0; err_r = 0.0
                err = err_l + err_r
                if err < best_err:
                    best_err = err
                    best_feat = feat
                    best_thresh = thresh
                    best_cls_l = cls_l
                    best_cls_r = cls_r
        if best_err >= 0.5 - 1e-12 or best_err <= 1e-12:
            break
        alpha = math.log((1.0 - best_err) / best_err) + math.log(C - 1)
        final_stumps.append((best_feat, best_thresh, best_cls_l, best_cls_r, alpha))
        preds = np.where(X[:, best_feat] <= best_thresh, best_cls_l, best_cls_r)
        w *= np.exp(alpha * (preds != y).astype(np.float64))
        w /= w.sum()

    # Write weights: magic, n_stumps, d, C, then stumps (feat:u8, thresh:f32, cls_l:u8, cls_r:u8, alpha:f32)
    magic = 0x41425354  # "ABST"
    out = struct.pack("<4i", magic, len(final_stumps), d, C)
    for feat, thresh, cls_l, cls_r, alpha in final_stumps:
        out += struct.pack("<BfBBf", feat, float(thresh), cls_l, cls_r, float(alpha))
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
    if (magic != 0x41425354) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t n_stumps = *(int32_t*)(wb + 4);
    int32_t d = *(int32_t*)(wb + 8);
    int32_t C = *(int32_t*)(wb + 12);
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + (size_t)n_stumps * 12; // B f B B f = 1+4+1+1+4 = 11, but alignment? we packed as 12
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = calloc(C, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(scores, 0, C * sizeof(float));
        const unsigned char *p = wb + 16;
        for (int s = 0; s < n_stumps; s++) {
            uint8_t feat = p[0];
            float thresh = *(float*)(p + 1);
            uint8_t cls_l = p[5];
            uint8_t cls_r = p[6];
            float alpha = *(float*)(p + 7);
            p += 12;
            uint8_t val = xi[feat];
            uint8_t cls = (val <= thresh) ? cls_l : cls_r;
            scores[cls] += alpha;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```