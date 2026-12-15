```hypothesis
Family: label-booststump (AdaBoost.SAMME with decision stumps).
Why: Optdigits has 64 ordinal features (0-16) where single-pixel thresholds are informative. Stumps are extremely fast at inference (one compare + one add per stump) and SAMME handles 10 classes natively. With ~100-200 stumps we expect >0.97 accuracy at <1000 Ir/item, beating label-linear (0.9613, 5059 Ir/item) and label-mlp16 (0.9770, 8686 Ir/item) on cost.
Failure signal: If dev accuracy ≤0.9613 or Ir/item ≥5000, the family does not improve on label-linear.
```

```python
"""label-booststump: AdaBoost.SAMME with decision stumps for ordinal byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-threaded, stdlib+numpy only.
Weights format: magic(0x42535431), M, d, C; then M records of (feat:u8, thresh:u8, cl:u8, cr:u8, alpha:f32)."""
import json, struct, sys
import numpy as np

SEED = 1
CANDIDATE_M = [50, 100, 150, 200, 300, 400]  # tuned on last 20% of train.in

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def best_stump(X, y, w, d, C):
    """Return (feat, thresh, class_left, class_right, alpha, weighted_err)."""
    best_err = 1.0
    best = None
    n = X.shape[0]
    for j in range(d):
        xj = X[:, j]
        # thresholds 0..15 (values are 0..16)
        for t in range(16):
            mask = xj <= t
            if mask.sum() == 0 or (~mask).sum() == 0:
                continue
            # best class for left
            w_left = np.bincount(y[mask], weights=w[mask], minlength=C)
            cl = int(w_left.argmax())
            # best class for right
            w_right = np.bincount(y[~mask], weights=w[~mask], minlength=C)
            cr = int(w_right.argmax())
            # weighted error
            err = w.sum() - (w_left[cl] + w_right[cr])
            if err < best_err:
                best_err = err
                best = (j, t, cl, cr)
    if best is None:
        return None
    j, t, cl, cr = best
    err = best_err / w.sum()
    if err >= 1.0 - 1.0/C or err <= 0:
        return None
    alpha = np.log((1.0 - err) / err) + np.log(C - 1)
    return (j, t, cl, cr, alpha, err)

def train_boost(X, y, d, C, M, rng):
    n = X.shape[0]
    w = np.ones(n, np.float64) / n
    stumps = []
    for _ in range(M):
        res = best_stump(X, y, w, d, C)
        if res is None:
            break
        j, t, cl, cr, alpha, err = res
        stumps.append((j, t, cl, cr, alpha))
        # update weights
        mask = X[:, j] <= t
        pred = np.where(mask, cl, cr)
        w *= np.exp(alpha * (pred != y))
        w /= w.sum()
    return stumps

def eval_boost(X, y, stumps, C):
    n = X.shape[0]
    votes = np.zeros((n, C), np.float64)
    for (j, t, cl, cr, alpha) in stumps:
        mask = X[:, j] <= t
        votes[mask, cl] += alpha
        votes[~mask, cr] += alpha
    pred = votes.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    n = X.shape[0]
    # tuning split: last 20%
    split = int(0.8 * n)
    X_tr, X_tune = X[:split], X[split:]
    y_tr, y_tune = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_M, best_acc = CANDIDATE_M[0], -1.0
    for M in CANDIDATE_M:
        stumps = train_boost(X_tr, y_tr, d, C, M, rng)
        if not stumps:
            continue
        acc = eval_boost(X_tune, y_tune, stumps, C)
        if acc > best_acc:
            best_acc, best_M = acc, M

    # retrain on all data
    final_stumps = train_boost(X, y, d, C, best_M, rng)
    M_final = len(final_stumps)

    # pack weights
    # magic 0x42535431 ("BST1" little-endian), M, d, C
    hdr = struct.pack("<4i", 0x42535431, M_final, d, C)
    body = bytearray()
    for (j, t, cl, cr, alpha) in final_stumps:
        body += struct.pack("<BBBBf", j, t, cl, cr, alpha)
    open(sys.argv[4], "wb").write(hdr + body)

if __name__ == "__main__":
    main()
```

```c
/* label-booststump inference: ./infer weights.bin in.rec N
 * Each input record: d bytes (pixels). Output: one byte class (argmax weighted votes). */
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
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x42535431) { fprintf(stderr, "bad magic\n"); return 3; }
    int M = hd[1], d = hd[2], C = hd[3];
    if (M <= 0 || d <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + (long)M * (4 + 4); /* 4 bytes + float */
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    struct Stump { uint8_t feat, thresh, cl, cr; float alpha; } *st = (struct Stump *)(wb + 16);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *votes = calloc(C, sizeof(float));
    unsigned char out[1];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(votes, 0, C * sizeof(float));
        for (int m = 0; m < M; m++) {
            struct Stump s = st[m];
            if (xi[s.feat] <= s.thresh) votes[s.cl] += s.alpha;
            else votes[s.cr] += s.alpha;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (votes[c] > votes[best]) best = (unsigned char)c;
        out[0] = best;
        put_rec(stdout, out, 1);
    }
    return 0;
}
```