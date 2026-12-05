```hypothesis
Family: label-adaboost-stumps (multiclass AdaBoost with decision stumps).
Why: Optdigits has 64 ordinal features (0–16) where single-pixel thresholds are informative. Stumps are extremely fast at inference (one comparison + one add per stump) and AdaBoost often reaches near-GBDT accuracy with fewer iterations. Deterministic SAMME with tie-breaking by feature/threshold/class ensures reproducibility.
Failure signal: If dev accuracy ≤ 0.9613 (label-linear) or inference cost exceeds label-linear by >20%, the family does not justify its complexity.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
MAX_STUMPS = 200
STUMP_STEP = 10  # evaluate every 10 stumps on tuning split

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def best_stump(X, y, w, C):
    n, d = X.shape
    best_err = 1.0
    best_j = 0
    best_t = 0
    best_left = 0
    best_right = 0
    # For each feature
    for j in range(d):
        vals = X[:, j]
        # For each possible threshold (0..15, since values 0..16)
        for t in range(16):
            left_mask = vals <= t
            right_mask = ~left_mask
            if not left_mask.any() or not right_mask.any():
                continue
            # Weighted class counts
            left_counts = np.bincount(y[left_mask], weights=w[left_mask], minlength=C)
            right_counts = np.bincount(y[right_mask], weights=w[right_mask], minlength=C)
            left_class = int(np.argmax(left_counts))
            right_class = int(np.argmax(right_counts))
            # Predictions
            pred = np.where(left_mask, left_class, right_class)
            err = float(np.sum(w[pred != y]))
            if err < best_err:
                best_err = err
                best_j = j
                best_t = t
                best_left = left_class
                best_right = right_class
    return best_err, best_j, best_t, best_left, best_right

def train_adaboost(X, y, C, max_stumps):
    n = X.shape[0]
    w = np.ones(n, dtype=np.float64) / n
    stumps = []  # each: (j, t, left, right, alpha)
    for _ in range(max_stumps):
        err, j, t, left, right = best_stump(X, y, w, C)
        if err >= 1.0 - 1.0/C or err <= 0.0:
            # No improvement or perfect
            alpha = 0.0
            stumps.append((j, t, left, right, alpha))
            break
        alpha = math.log((1.0 - err) / err) + math.log(C - 1)
        stumps.append((j, t, left, right, alpha))
        # Update weights
        pred = np.where(X[:, j] <= t, left, right)
        w *= np.exp(alpha * (pred != y).astype(np.float64))
        w /= w.sum()
    return stumps

def predict_stumps(X, stumps, C):
    n = X.shape[0]
    scores = np.zeros((n, C), dtype=np.float64)
    for (j, t, left, right, alpha) in stumps:
        if alpha == 0.0:
            continue
        mask = X[:, j] <= t
        scores[mask, left] += alpha
        scores[~mask, right] += alpha
    return np.argmax(scores, axis=1)

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n_all = len(y_all)
    # Tuning split: last 20%
    n_tune = n_all // 5
    n_train = n_all - n_tune
    X_train, y_train = X_all[:n_train], y_all[:n_train]
    X_tune, y_tune = X_all[n_train:], y_all[n_train:]

    rng = np.random.default_rng(SEED)
    # Train a long sequence once, then evaluate prefixes on tuning set
    stumps_full = train_adaboost(X_train, y_train, C, MAX_STUMPS)
    best_acc = -1.0
    best_T = len(stumps_full)
    # Evaluate every STUMP_STEP
    for T in range(STUMP_STEP, len(stumps_full) + 1, STUMP_STEP):
        preds = predict_stumps(X_tune, stumps_full[:T], C)
        acc = np.mean(preds == y_tune)
        if acc > best_acc:
            best_acc = acc
            best_T = T
    # Retrain on all data with best_T
    final_stumps = train_adaboost(X_all, y_all, C, best_T)
    # Write weights
    # Magic: 0x4142534D ('ABSM')
    out = struct.pack("<4i", 0x4142534D, d, C, len(final_stumps))
    for (j, t, left, right, alpha) in final_stumps:
        out += struct.pack("<BBBBf", j, t, left, right, float(alpha))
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
    if (magic != 0x4142534D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    int C = wb[8] | wb[9] << 8 | wb[10] << 16 | wb[11] << 24;
    int T = wb[12] | wb[13] << 8 | wb[14] << 16 | wb[15] << 24;
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + (long)T * 8L;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    struct Stump { uint8_t j, t, left, right; float alpha; };
    struct Stump *stumps = malloc(T * sizeof(struct Stump));
    unsigned char *p = wb + 16;
    for (int i = 0; i < T; i++) {
        stumps[i].j = p[0];
        stumps[i].t = p[1];
        stumps[i].left = p[2];
        stumps[i].right = p[3];
        float alpha;
        memcpy(&alpha, p + 4, 4);
        stumps[i].alpha = alpha;
        p += 8;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = 0.0f;
        for (int s = 0; s < T; s++) {
            float alpha = stumps[s].alpha;
            if (alpha == 0.0f) continue;
            uint8_t val = xi[stumps[s].j];
            int cls = (val <= stumps[s].t) ? stumps[s].left : stumps[s].right;
            scores[cls] += alpha;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```