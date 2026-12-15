```hypothesis
Family: label-booststump (multi-class AdaBoost.SAMME on decision stumps).
Why: Optdigits pixels (0..16) are individually discriminative; a stump thresholds one pixel and votes for a class. Boosting 200 stumps combines these weak rules non-linearly. Inference is ~200 comparisons + adds per item (far fewer ops than label-linear's 64 table lookups), so it should beat label-linear's 0.9613 accuracy at lower CPU cost.
Failure signal: dev accuracy ≤ 0.9613 or instructions/item ≥ label-linear's 5058.
```

```python
"""label-booststump: Multi-class AdaBoost.SAMME on decision stumps for ordinal byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x4253544D, int32 M, then M stumps (uint8 feat, uint8 thresh, uint8 cls_le, uint8 cls_gt, float32 alpha)."""
import json, struct, sys
import numpy as np

SEED = 1
M = 200          # number of boosting rounds
CLASSES = 10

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
    assert d == 64 and CLASSES == card["classes"]

    w = np.ones(n, dtype=np.float64) / n
    stumps = []  # list of (feat, thresh, cls_le, cls_gt, alpha)

    for _ in range(M):
        best_err = np.inf
        best = None
        # For each feature, compute weighted class counts per pixel value (0..16)
        for j in range(d):
            # wclass[v, c] = total weight of samples with X[:,j]==v and y==c
            wclass = np.zeros((17, CLASSES), dtype=np.float64)
            for c in range(CLASSES):
                mask = (y == c)
                if np.any(mask):
                    wclass[:, c] = np.bincount(X[mask, j], weights=w[mask], minlength=17)
            left_cum = np.cumsum(wclass, axis=0)          # shape (17, CLASSES)
            total = wclass.sum(axis=0)                     # (CLASSES,)
            # thresholds 0..15 (split between v and v+1)
            for t in range(16):
                left = left_cum[t]
                right = total - left
                cls_le = int(left.argmax())
                cls_gt = int(right.argmax())
                err = (left.sum() - left[cls_le]) + (right.sum() - right[cls_gt])
                if err < best_err:
                    best_err = err
                    best = (j, t, cls_le, cls_gt)
        if best is None or best_err >= 0.9 * w.sum():
            break
        j, t, cls_le, cls_gt = best
        alpha = np.log((w.sum() - best_err) / best_err) + np.log(CLASSES - 1)
        # update weights
        pred = np.where(X[:, j] > t, cls_gt, cls_le)
        w *= np.exp(alpha * (pred != y))
        w /= w.sum()
        stumps.append((j, t, cls_le, cls_gt, alpha))

    # pack weights
    magic = 0x4253544D  # BSTM
    M_actual = len(stumps)
    out = struct.pack("<2i", magic, M_actual)
    for (j, t, cls_le, cls_gt, alpha) in stumps:
        out += struct.pack("<4Bf", j, t, cls_le, cls_gt, np.float32(alpha))
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-booststump infer: ./infer weights.bin in.rec N
 * Each input record: 64 bytes (pixels). Output: 1 byte class (0..9). */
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
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x4253544D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t M = *(int32_t*)(wb + 4);
    if (M < 0 || nw != 8 + (long)M * 8) { fprintf(stderr, "bad weights size\n"); return 3; }

    struct Stump { uint8_t feat, thresh, cls_le, cls_gt; float alpha; };
    struct Stump *stumps = (struct Stump*)(wb + 8);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        float scores[10] = {0};
        for (int s = 0; s < M; s++) {
            struct Stump *st = &stumps[s];
            uint8_t val = xi[st->feat];
            if (val > st->thresh) scores[st->cls_gt] += st->alpha;
            else scores[st->cls_le] += st->alpha;
        }
        unsigned char best = 0;
        for (int c = 1; c < 10; c++) if (scores[c] > scores[best]) best = c;
        out_byte = best;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```