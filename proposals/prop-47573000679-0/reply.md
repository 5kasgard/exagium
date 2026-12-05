```hypothesis
Family: label-adaboost (AdaBoost with decision stumps, one-vs-all).
Why: Decision stumps on raw 0..16 pixel values are extremely fast at inference (few hundred integer compares + float adds) and capture non-linear boundaries that linear models miss. One-vs-all AdaBoost with 30 stumps per class (300 total) should exceed label-linear's 96.1% while staying well below label-mlp16's 8.7k Ir/item.
Failure signal: Dev accuracy ≤ 0.961 or Ir/item ≥ 8000.
```
```python
"""label-adaboost: AdaBoost with decision stumps (one-vs-all) for optdigits.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-threaded, stdlib+numpy only.
Weights format: magic(0x41444142), n_classes, n_features, n_stumps_per_class,
then per class per stump: uint8 feature, uint8 threshold, int8 polarity, float32 alpha."""
import json, struct, sys
import numpy as np

SEED = 1
N_STUMPS_PER_CLASS = 30  # total 300 stumps for 10 classes
MAGIC = 0x41444142  # 'ADAB'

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
    assert d == 64 and C == 10

    rng = np.random.default_rng(SEED)

    # Precompute per-feature histograms of values (0..16) for speed
    # For each feature, we need weighted counts of positives/negatives per value.
    # We'll compute on the fly per class per iteration using bincount.

    all_stumps = []  # list of (feature, threshold, polarity, alpha) per class
    for c in range(C):
        y_bin = (y == c).astype(np.float32) * 2 - 1  # +1 for class c, -1 otherwise
        w = np.ones(n, dtype=np.float32) / n
        class_stumps = []
        for _ in range(N_STUMPS_PER_CLASS):
            # Find best stump: min weighted error over feature, threshold, polarity
            best_err = 1.0
            best_feat = 0
            best_thresh = 0
            best_pol = 1
            # For each feature, compute weighted pos/neg counts per pixel value (0..16)
            for feat in range(d):
                vals = X[:, feat]  # 0..16
                # Weighted counts for positives and negatives at each value
                pos_counts = np.zeros(17, dtype=np.float32)
                neg_counts = np.zeros(17, dtype=np.float32)
                np.add.at(pos_counts, vals, np.where(y_bin > 0, w, 0))
                np.add.at(neg_counts, vals, np.where(y_bin < 0, w, 0))
                # Prefix sums for thresholds: predict +1 if val > thresh else -1 (polarity +1)
                # Error = sum_{v<=thresh} neg + sum_{v>thresh} pos
                pos_cum = np.cumsum(pos_counts)
                neg_cum = np.cumsum(neg_counts)
                total_pos = pos_cum[-1]
                total_neg = neg_cum[-1]
                # Thresholds 0..15 (since >16 is always false)
                for thresh in range(16):
                    err_pos = neg_cum[thresh] + (total_pos - pos_cum[thresh])
                    err_neg = pos_cum[thresh] + (total_neg - neg_cum[thresh])
                    if err_pos < best_err:
                        best_err = err_pos
                        best_feat = feat
                        best_thresh = thresh
                        best_pol = 1
                    if err_neg < best_err:
                        best_err = err_neg
                        best_feat = feat
                        best_thresh = thresh
                        best_pol = -1
            # Compute alpha
            if best_err >= 0.5:
                # No better than random; use small alpha and break?
                alpha = 0.0
            else:
                alpha = 0.5 * np.log((1.0 - best_err) / (best_err + 1e-12))
            # Update weights
            vals = X[:, best_feat]
            pred = np.where(vals > best_thresh, best_pol, -best_pol).astype(np.float32)
            w *= np.exp(-alpha * y_bin * pred)
            w_sum = w.sum()
            if w_sum == 0 or not np.isfinite(w_sum):
                w = np.ones(n, dtype=np.float32) / n
            else:
                w /= w_sum
            class_stumps.append((best_feat, best_thresh, best_pol, alpha))
        all_stumps.append(class_stumps)

    # Write weights
    out = struct.pack("<4i", MAGIC, C, d, N_STUMPS_PER_CLASS)
    for c in range(C):
        for (feat, thresh, pol, alpha) in all_stumps[c]:
            out += struct.pack("<BBb f", feat, thresh, pol, alpha)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-adaboost infer: ./infer weights.bin in.rec N
 * One-vs-all AdaBoost with decision stumps. Each stump: feature, threshold, polarity, alpha.
 * For each class, sum alpha * polarity * (x[feature] > threshold). Argmax wins. */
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
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x41444142) { fprintf(stderr, "bad magic\n"); return 3; }
    int C = hdr[1], d = hdr[2], S = hdr[3];
    if (C != 10 || d != 64 || S != 30) { fprintf(stderr, "bad header dims\n"); return 3; }
    size_t expect = 16 + (size_t)C * S * 7; /* 1+1+1+4 = 7 bytes per stump */
    if (nw != (long)expect) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expect); return 3; }

    /* stumps[class][stump] = {feat, thresh, pol, alpha} */
    struct Stump { uint8_t feat, thresh; int8_t pol; float alpha; } *stumps = (struct Stump *)(wb + 16);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float scores[10] = {0};
        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            for (int s = 0; s < S; s++) {
                struct Stump st = stumps[c * S + s];
                int cond = xi[st.feat] > st.thresh;
                sum += st.alpha * (cond ? st.pol : -st.pol);
            }
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```