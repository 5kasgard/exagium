```hypothesis
Family: label-stumpboost (boosted decision stumps with SAMME).
Why: Decision stumps are extremely fast at inference (one comparison per stump) and can model non-linear boundaries. Boosting (SAMME) combines many stumps into a strong multi-class classifier. On 8x8 optdigits, stumps on pixel thresholds should capture local patterns and beat linear (96.1%) while staying far cheaper than k-NN or GBDT. If dev accuracy stays ≤96.1%, stumps are too weak for this task.
```

```python
import json, math, struct, sys

import numpy as np

# Tuning: number of boosting rounds to try on validation split
T_CANDIDATES = [50, 100, 150, 200, 300, 400]
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def find_best_stump(X, y, weights, C):
    """Return (feature, threshold, class_left, class_right, error) for the best decision stump."""
    n, d = X.shape
    total_weight = weights.sum()
    best_err = float('inf')
    best_feat = best_thresh = best_cl = best_cr = -1

    # Precompute total class weights for right side initialization
    total_class_weights = np.bincount(y, weights=weights, minlength=C)

    for j in range(d):
        # counts[value][class] for values 0..16
        counts = np.zeros((17, C), dtype=np.float64)
        # Only 17 possible values, loop is fine
        for v in range(17):
            mask = (X[:, j] == v)
            if np.any(mask):
                counts[v] = np.bincount(y[mask], weights=weights[mask], minlength=C)

        # Cumulative sums for left side (<= threshold)
        cum = np.cumsum(counts, axis=0)          # shape (17, C)
        left_counts = cum[:16]                   # thresholds 0..15
        right_counts = cum[16] - left_counts     # total - left

        # Best class on each side
        best_left = np.argmax(left_counts, axis=1)
        best_right = np.argmax(right_counts, axis=1)
        left_w = left_counts[np.arange(16), best_left]
        right_w = right_counts[np.arange(16), best_right]
        errs = total_weight - (left_w + right_w)

        t = np.argmin(errs)
        if errs[t] < best_err:
            best_err = errs[t]
            best_feat = j
            best_thresh = t
            best_cl = best_left[t]
            best_cr = best_right[t]

    return best_feat, best_thresh, best_cl, best_cr, best_err

def train_stumpboost(X, y, C, T):
    n = X.shape[0]
    weights = np.ones(n, dtype=np.float64) / n
    stumps = []  # each: (feat, thresh, cl, cr, alpha)

    for _ in range(T):
        feat, thresh, cl, cr, err = find_best_stump(X, y, weights, C)
        if err >= 1.0 - 1.0 / C or err <= 0:
            break
        alpha = math.log((1.0 - err) / err) + math.log(C - 1)
        # Update weights
        pred = np.where(X[:, feat] <= thresh, cl, cr)
        incorrect = (pred != y).astype(np.float64)
        weights *= np.exp(alpha * incorrect)
        weights /= weights.sum()
        stumps.append((feat, thresh, cl, cr, alpha))
    return stumps

def predict_stumpboost(X, stumps, C):
    n = X.shape[0]
    scores = np.zeros((n, C), dtype=np.float64)
    for feat, thresh, cl, cr, alpha in stumps:
        left = X[:, feat] <= thresh
        scores[left, cl] += alpha
        scores[~left, cr] += alpha
    return np.argmax(scores, axis=1)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]

    # Split: last 20% for tuning (validation)
    split = int(n * 0.8)
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    best_T = T_CANDIDATES[0]
    best_acc = -1.0
    for T in T_CANDIDATES:
        stumps = train_stumpboost(X_tr, y_tr, C, T)
        if not stumps:
            acc = 0.0
        else:
            pred = predict_stumpboost(X_val, stumps, C)
            acc = (pred == y_val).mean()
        if acc > best_acc:
            best_acc = acc
            best_T = T

    # Retrain on full data
    final_stumps = train_stumpboost(X, y, C, best_T)

    # Write weights.bin
    # Header: magic(4), num_stumps(4), num_features(2), num_classes(2), reserved(4) = 16 bytes
    magic = 0x504D5453  # "STMP" little-endian
    num_stumps = len(final_stumps)
    num_features = X.shape[1]
    num_classes = C
    header = struct.pack("<IIHHI", magic, num_stumps, num_features, num_classes, 0)
    body = bytearray()
    for feat, thresh, cl, cr, alpha in final_stumps:
        body += struct.pack("<BBBBf", feat, thresh, cl, cr, alpha)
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "weights too small\n"); return 3; }

    // Parse header
    uint32_t magic = wbuf[0] | wbuf[1] << 8 | wbuf[2] << 16 | (uint32_t)wbuf[3] << 24;
    if (magic != 0x504D5453) { fprintf(stderr, "bad magic\n"); return 3; }
    uint32_t num_stumps = wbuf[4] | wbuf[5] << 8 | wbuf[6] << 16 | (uint32_t)wbuf[7] << 24;
    uint16_t num_features = wbuf[8] | wbuf[9] << 8;
    uint16_t num_classes = wbuf[10] | wbuf[11] << 8;
    // reserved bytes 12-15 ignored

    if (num_features != 64 || num_classes != 10) {
        fprintf(stderr, "bad feature/class count\n"); return 3;
    }
    size_t expected = 16 + (size_t)num_stumps * 8;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    // Load stumps
    struct Stump { uint8_t feat, thresh, cl, cr; float alpha; };
    struct Stump *stumps = malloc(num_stumps * sizeof(struct Stump));
    const unsigned char *p = wbuf + 16;
    for (uint32_t i = 0; i < num_stumps; i++) {
        stumps[i].feat = p[0];
        stumps[i].thresh = p[1];
        stumps[i].cl = p[2];
        stumps[i].cr = p[3];
        memcpy(&stumps[i].alpha, p + 4, 4);
        p += 8;
    }
    free(wbuf);

    unsigned char *xbuf = N ? slurp(argv[2], &nx) : NULL;
    float *scores = calloc(num_classes, sizeof(float));
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(xbuf, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        memset(scores, 0, num_classes * sizeof(float));
        for (uint32_t s = 0; s < num_stumps; s++) {
            uint8_t v = xi[stumps[s].feat];
            if (v <= stumps[s].thresh) scores[stumps[s].cl] += stumps[s].alpha;
            else scores[stumps[s].cr] += stumps[s].alpha;
        }
        unsigned char best = 0;
        for (int c = 1; c < num_classes; c++)
            if (scores[c] > scores[best]) best = (unsigned char)c;
        out_byte = best;
        put_rec(stdout, &out_byte, 1);
    }
    free(xbuf);
    free(stumps);
    free(scores);
    return 0;
}
```