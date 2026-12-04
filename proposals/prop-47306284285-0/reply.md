```hypothesis
Family: label-boostedstumps (multi-class AdaBoost with decision stumps).
Why: 64 ordinal pixel features (0–16) have simple threshold structure; stumps capture non-linearities cheaply. SAMME boosting combines many weak learners for strong accuracy. Inference is ~200 stumps × 1 feature check + add → far below label-linear’s 5k Ir/item.
Failure: dev accuracy ≤ 0.9613 (label-linear) or Ir/item ≥ 5000.
```
```python
"""label-boostedstumps: Multi-class AdaBoost (SAMME) with decision stumps.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format: magic 0x4253544D, int32 M, C, d; then M stumps:
  uint8 feat, uint8 thresh, float32 alpha, uint8 left_cls, uint8 right_cls
"""
import json, math, struct, sys
import numpy as np

SEED = 1
CANDIDATE_STUMPS = [50, 100, 150, 200, 250, 300]  # tuned on last 20%
TUNE_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def best_stump(X, y, w, n_classes):
    n, d = X.shape
    best_err = 1.0
    best_feat = best_thresh = best_left = best_right = 0
    for feat in range(d):
        vals = X[:, feat]
        # thresholds between 0..15 (values 0..16)
        for thresh in range(16):
            left_mask = vals <= thresh
            right_mask = ~left_mask
            if not left_mask.any() or not right_mask.any():
                continue
            # weighted majority class on each side
            left_w = w[left_mask]
            right_w = w[right_mask]
            left_y = y[left_mask]
            right_y = y[right_mask]
            left_cls = np.bincount(left_y, weights=left_w, minlength=n_classes).argmax()
            right_cls = np.bincount(right_y, weights=right_w, minlength=n_classes).argmax()
            pred = np.where(left_mask, left_cls, right_cls)
            err = (w * (pred != y)).sum()
            if err < best_err:
                best_err = err
                best_feat, best_thresh = feat, thresh
                best_left, best_right = left_cls, right_cls
    return best_feat, best_thresh, best_left, best_right, best_err

def samme_train(X, y, n_classes, M):
    n = X.shape[0]
    w = np.ones(n, np.float64) / n
    stumps = []
    rng = np.random.default_rng(SEED)
    for _ in range(M):
        feat, thresh, left_cls, right_cls, err = best_stump(X, y, w, n_classes)
        if err == 0.0 or err >= 1.0 - 1.0 / n_classes:
            # perfect or no better than random
            alpha = 0.0
        else:
            alpha = math.log((1.0 - err) / err) + math.log(n_classes - 1)
        # update weights
        left_mask = X[:, feat] <= thresh
        pred = np.where(left_mask, left_cls, right_cls)
        w *= np.exp(alpha * (pred != y))
        w /= w.sum()
        stumps.append((feat, thresh, alpha, left_cls, right_cls))
    return stumps

def evaluate(X, y, stumps, n_classes):
    scores = np.zeros((X.shape[0], n_classes), np.float64)
    for feat, thresh, alpha, left_cls, right_cls in stumps:
        left_mask = X[:, feat] <= thresh
        scores[left_mask, left_cls] += alpha
        scores[~left_mask, right_cls] += alpha
    pred = scores.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]
    tune_size = int(n * TUNE_FRAC)
    X_tr, X_te = X[:-tune_size], X[-tune_size:]
    y_tr, y_te = y[:-tune_size], y[-tune_size:]

    best_M = CANDIDATE_STUMPS[0]
    best_acc = -1.0
    for M in CANDIDATE_STUMPS:
        stumps = samme_train(X_tr, y_tr, C, M)
        acc = evaluate(X_te, y_te, stumps, C)
        if acc > best_acc:
            best_acc, best_M = acc, M

    # retrain on all data
    final_stumps = samme_train(X, y, C, best_M)

    # write weights.bin
    magic = 0x4253544D  # 'BSTM'
    out = struct.pack("<4i", magic, len(final_stumps), C, d)
    for feat, thresh, alpha, left_cls, right_cls in final_stumps:
        out += struct.pack("<BBfBB", feat, thresh, alpha, left_cls, right_cls)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-boostedstumps infer.c: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: one byte class (argmax).
 * Weights format: magic 0x4253544D, int32 M, C, d; M stumps of (uint8 feat, uint8 thresh, float32 alpha, uint8 left_cls, uint8 right_cls). */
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
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x4253544D) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    int M = hd[1], C = hd[2], d = hd[3];
    if (C < 1 || C > 256 || M < 0 || nw != 16 + (long)M * (1+1+4+1+1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = calloc(C, sizeof(float));
    struct Stump { uint8_t feat, thresh, left_cls, right_cls; float alpha; } *stumps = (struct Stump *)(wb + 16);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(scores, 0, C * sizeof(float));
        for (int m = 0; m < M; m++) {
            struct Stump s = stumps[m];
            uint8_t v = xi[s.feat];
            if (v <= s.thresh) scores[s.left_cls] += s.alpha;
            else scores[s.right_cls] += s.alpha;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```