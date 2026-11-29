```hypothesis
Family: label-boost (gradient-boosted decision stumps with histogram split finding).
Why: Adult has 14 ordinal/categorical features binned to 0-255; histogram-based boosting on these discrete values is extremely fast, handles non-linearities and interactions better than linear models, and often matches GBDT accuracy with far fewer operations. The fixed 256 bins per feature make split finding O(features*bins) per round, so training is deterministic and quick. Inference is just a handful of integer comparisons and additions per stump.
Failure signal: If dev accuracy is ≤0.8524 (label-linear) or Ir/item exceeds label-linear's 719, the approach does not justify its complexity.
```

```python
"""label-boost: gradient-boosted decision stumps for tabular byte features.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic, single-threaded, numpy + stdlib only."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameter grid for tuning split (last 20% of train.in)
GRID_ROUNDS = [100, 200, 300]
GRID_LR = [0.05, 0.1, 0.2]
LAMBDA_REG = 1.0  # L2 regularization on leaf weights
MAGIC = 0x424F4F53  # "BOOS"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_boost(X, y, num_rounds, lr):
    """Train gradient boosting on full data, return (init_score, stumps)."""
    n, d = X.shape
    # Initial prediction: log-odds
    pos = y.sum()
    neg = n - pos
    init_score = math.log(pos / neg) if pos > 0 and neg > 0 else 0.0
    preds = np.full(n, init_score, dtype=np.float64)
    stumps = []  # each: (feature, threshold, left_w, right_w)

    for _ in range(num_rounds):
        # Logistic loss gradients and hessians
        p = 1.0 / (1.0 + np.exp(-preds))
        g = p - y
        h = p * (1.0 - p)

        best_gain = -1.0
        best_feature = -1
        best_threshold = -1
        best_G_left = best_H_left = best_G_right = best_H_right = 0.0

        # For each feature, build histograms of g and h over 256 bins
        for j in range(d):
            # bin sums
            bin_g = np.bincount(X[:, j], weights=g, minlength=256)
            bin_h = np.bincount(X[:, j], weights=h, minlength=256)
            cum_g = np.cumsum(bin_g)
            cum_h = np.cumsum(bin_h)
            total_g = cum_g[-1]
            total_h = cum_h[-1]

            # Consider thresholds 0..254 (left non-empty, right non-empty)
            G_left = cum_g[:-1]
            H_left = cum_h[:-1]
            G_right = total_g - G_left
            H_right = total_h - H_left

            # Gain with L2 regularization
            gain = (G_left**2 / (H_left + LAMBDA_REG) +
                    G_right**2 / (H_right + LAMBDA_REG) -
                    total_g**2 / (total_h + LAMBDA_REG))
            # Ignore splits where either side has zero hessian (should not happen with L2)
            idx = np.argmax(gain)
            if gain[idx] > best_gain:
                best_gain = gain[idx]
                best_feature = j
                best_threshold = idx
                best_G_left = G_left[idx]
                best_H_left = H_left[idx]
                best_G_right = G_right[idx]
                best_H_right = H_right[idx]

        if best_gain <= 0:
            break  # no further improvement

        # Leaf weights
        left_w = -best_G_left / (best_H_left + LAMBDA_REG)
        right_w = -best_G_right / (best_H_right + LAMBDA_REG)

        # Update predictions
        mask = X[:, best_feature] <= best_threshold
        preds[mask] += lr * left_w
        preds[~mask] += lr * right_w

        stumps.append((best_feature, best_threshold, left_w, right_w))

    return init_score, stumps

def evaluate(X, y, init_score, stumps, lr):
    """Compute accuracy on given data."""
    n = X.shape[0]
    preds = np.full(n, init_score, dtype=np.float64)
    for feat, thr, lw, rw in stumps:
        mask = X[:, feat] <= thr
        preds[mask] += lr * lw
        preds[~mask] += lr * rw
    prob = 1.0 / (1.0 + np.exp(-preds))
    pred_class = (prob > 0.5).astype(np.int64)
    return np.mean(pred_class == y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    n = X.shape[0]

    # Tuning split: last 20% in file order
    tune_size = int(0.2 * n)
    train_idx = slice(0, n - tune_size)
    tune_idx = slice(n - tune_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    # Grid search on tuning split
    best_acc = -1.0
    best_rounds = GRID_ROUNDS[0]
    best_lr = GRID_LR[0]
    for rounds in GRID_ROUNDS:
        for lr in GRID_LR:
            init, stumps = train_boost(X_train, y_train, rounds, lr)
            acc = evaluate(X_tune, y_tune, init, stumps, lr)
            if acc > best_acc:
                best_acc = acc
                best_rounds = rounds
                best_lr = lr

    # Retrain on full data with best hyperparameters
    init_score, stumps = train_boost(X, y, best_rounds, best_lr)

    # Write weights.bin
    # Header: magic (i), d (i), num_stumps (i), lr (f), init_score (f)
    # Then per stump: feature (B), threshold (B), pad (H), left_w (f), right_w (f)
    S = len(stumps)
    header = struct.pack("<iiiif", MAGIC, d, S, best_lr, init_score)
    body = bytearray()
    for feat, thr, lw, rw in stumps:
        body += struct.pack("<BBHff", feat, thr, 0, float(lw), float(rw))
    out = header + body
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-boost infer.c: gradient-boosted decision stumps for byte features.
 * ./infer weights.bin in.rec N  -> writes N output records (1 byte each) to stdout */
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
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }

    // Parse header
    uint32_t magic = wbuf[0] | wbuf[1] << 8 | wbuf[2] << 16 | wbuf[3] << 24;
    if (magic != 0x424F4F53) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = wbuf[4] | wbuf[5] << 8 | wbuf[6] << 16 | wbuf[7] << 24;
    int S = wbuf[8] | wbuf[9] << 8 | wbuf[10] << 16 | wbuf[11] << 24;
    float lr = *(float*)(wbuf + 12);
    float init_score = *(float*)(wbuf + 16);

    // Validate file size: header 20 bytes + S * 12 bytes (BBHff)
    long expected = 20 + (long)S * 12;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    // Stumps start at offset 20
    unsigned char *stumps = wbuf + 20;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = init_score;
        for (int s = 0; s < S; s++) {
            unsigned char *st = stumps + s * 12;
            uint8_t feat = st[0];
            uint8_t thr = st[1];
            // st[2], st[3] are padding
            float left_w = *(float*)(st + 4);
            float right_w = *(float*)(st + 8);
            if (xi[feat] <= thr) score += lr * left_w;
            else score += lr * right_w;
        }
        float prob = 1.0f / (1.0f + expf(-score));
        out_byte = (prob > 0.5f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```