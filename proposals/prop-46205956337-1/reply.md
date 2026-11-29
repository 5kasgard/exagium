```hypothesis
Family: label-boosted-stumps (SAMME with decision stumps on raw ordinal pixels).
Why: Optdigits has 64 low-cardinality ordinal features (0–16). Boosted stumps capture non-linear interactions with minimal inference cost (only integer comparisons and float additions). SAMME is deterministic, parallelizes across classes implicitly, and tunes the number of stumps on the held-out 20%.
Failure signal: dev accuracy < 0.96 or instructions/item > 20000 (well above label-linear's 5058).
```

```python
"""label-boosted-stumps: SAMME boosting with decision stumps for multiclass.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
# Candidate numbers of stumps to try on the tuning split
CANDIDATE_MS = [10, 20, 30, 40, 50, 60, 80, 100, 150, 200]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_stumps(X, y, w, C):
    """Find the best decision stump for weighted data (X, y).
    Returns (feature_idx, threshold_k, class_left, class_right, weighted_error)."""
    n, d = X.shape
    best_err = float('inf')
    best_j = best_k = best_cl = best_cr = 0
    # thresholds are k + 0.5 for k in 0..15
    for j in range(d):
        xj = X[:, j]
        for k in range(16):
            t = k + 0.5
            left = xj <= t
            right = ~left
            # weighted majority class on left
            if np.any(left):
                cl = np.argmax(np.bincount(y[left], weights=w[left], minlength=C))
            else:
                cl = 0
            if np.any(right):
                cr = np.argmax(np.bincount(y[right], weights=w[right], minlength=C))
            else:
                cr = 0
            pred = np.where(left, cl, cr)
            err = np.sum(w[pred != y])
            if err < best_err:
                best_err = err
                best_j, best_k, best_cl, best_cr = j, k, cl, cr
    return best_j, best_k, best_cl, best_cr, best_err

def samme_train(X, y, M, C, rng):
    """Train SAMME with M stumps. Returns list of stumps: (j, k, cl, cr, alpha)."""
    n = X.shape[0]
    w = np.ones(n, dtype=np.float64) / n
    stumps = []
    for _ in range(M):
        j, k, cl, cr, err = train_stumps(X, y, w, C)
        if err == 0.0:
            # perfect stump, give it large weight and stop early
            alpha = 100.0
            stumps.append((j, k, cl, cr, alpha))
            break
        # SAMME alpha
        alpha = math.log((1.0 - err) / err) + math.log(C - 1)
        stumps.append((j, k, cl, cr, alpha))
        # update weights
        left = X[:, j] <= (k + 0.5)
        pred = np.where(left, cl, cr)
        w *= np.exp(alpha * (pred != y).astype(np.float64))
        w /= np.sum(w)
    return stumps

def evaluate(X, y, stumps, C):
    n = X.shape[0]
    scores = np.zeros((n, C), dtype=np.float64)
    for j, k, cl, cr, alpha in stumps:
        left = X[:, j] <= (k + 0.5)
        # vectorized addition
        scores[left, cl] += alpha
        scores[~left, cr] += alpha
    preds = np.argmax(scores, axis=1)
    return np.mean(preds == y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    # last 20% for tuning (file order)
    tune_size = n // 5
    train_X, train_y = X[:-tune_size], y[:-tune_size]
    tune_X, tune_y = X[-tune_size:], y[-tune_size:]

    rng = np.random.default_rng(SEED)
    best_M, best_acc = CANDIDATE_MS[0], -1.0
    for M in CANDIDATE_MS:
        stumps = samme_train(train_X, train_y, M, C, rng)
        acc = evaluate(tune_X, tune_y, stumps, C)
        if acc > best_acc:
            best_acc, best_M = acc, M

    # retrain on all data with best_M
    final_stumps = samme_train(X, y, best_M, C, rng)

    # write weights.bin
    # magic 0x4253544D ('BSTM'), version 1, C, M, then per stump: j (u8), k (u8), cl (u8), cr (u8), alpha (f32)
    magic = 0x4253544D
    version = 1
    M = len(final_stumps)
    out = struct.pack("<IIII", magic, version, C, M)
    for j, k, cl, cr, alpha in final_stumps:
        out += struct.pack("<BBBBf", j, k, cl, cr, float(alpha))
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-boosted-stumps inference: ./infer weights.bin in.rec N
 * Input records: 64 bytes each. Output: one byte class per record. */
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
    if (nw < 16) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x4253544D || hd[1] != 1) { fprintf(stderr, "bad weights magic/version\n"); return 3; }
    int C = hd[2], M = hd[3];
    if (C != 10 || M < 1) { fprintf(stderr, "bad C or M\n"); return 3; }
    long expected = 16 + (long)M * 8;
    if (nw != expected) { fprintf(stderr, "weights size mismatch: %ld vs %ld\n", nw, expected); return 3; }

    /* stumps: j (u8), k (u8), cl (u8), cr (u8), alpha (f32) */
    unsigned char *stump_data = wb + 16;
    unsigned char *j_arr = malloc(M);
    unsigned char *k_arr = malloc(M);
    unsigned char *cl_arr = malloc(M);
    unsigned char *cr_arr = malloc(M);
    float *alpha_arr = malloc(M * sizeof(float));
    for (int i = 0; i < M; i++) {
        unsigned char *p = stump_data + i * 8;
        j_arr[i] = p[0];
        k_arr[i] = p[1];
        cl_arr[i] = p[2];
        cr_arr[i] = p[3];
        memcpy(&alpha_arr[i], p + 4, 4);
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float scores[10];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        memset(scores, 0, sizeof(scores));
        for (int s = 0; s < M; s++) {
            int feat = j_arr[s];
            int thr = k_arr[s];           // threshold = thr + 0.5
            int cl = cl_arr[s];
            int cr = cr_arr[s];
            float alpha = alpha_arr[s];
            if (xi[feat] > thr) scores[cr] += alpha;
            else scores[cl] += alpha;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```