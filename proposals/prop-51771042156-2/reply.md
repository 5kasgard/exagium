```hypothesis
Family: label-xtr — extremely randomized trees (Extra-Trees ensemble, bagged votes), distinct from
the existing boosted label-gbdt (no boosting, no gain search: each node picks one random feature and a
uniformly random cut between its min and max, stopping on purity/depth).
Why: optdigits is 64 ordinal byte features with strong local structure; random-cut axis trees are nearly
variance-free at this sample size (2867) and typically land ~0.97–0.98, comparable to GBDT, while
inference is only T short root-to-leaf traversals (~128 x ~10 node hops), well under label-gbdt's
41743 Ir/item and also under label-mlp16's 8686 if I keep T modest.
Falsification: if tuning-split-selected (T, MAXD) give dev accuracy below 0.9791 at higher Ir/item than
gbdt, or below label-mlp16 accuracy at higher cost, the family does not earn its place.
```
```python
"""label-xtr: extremely randomized trees (Extra-Trees) for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Each tree: at every node pick one uniformly random feature and a uniformly random cut in [min,max] of
that feature among the node's samples (no gain search -> very low variance with many trees). Stop on
pure node, max depth, or node budget. Leaf stores the majority class (ties: smallest).
Weights: int32 magic 0x31525458 ('XTR1'), T (trees), NT (nodes/tree), C; then T*NT nodes, each
20 bytes: feat int32 (-1 = leaf), thresh float32, left int32, right int32, cls int32."""
import json, struct, sys

import numpy as np

NTREES, NT, MAXD, SEED, RETRIES = 128, 2048, 12, 1, 8
MAGIC = 0x31525458


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_tree(X, y, C, rng):
    feat = np.full(NT, -1, np.int32)
    thr = np.zeros(NT, np.float32)
    left = np.full(NT, -1, np.int32)
    right = np.full(NT, -1, np.int32)
    cls = np.zeros(NT, np.int32)
    stack = [(0, np.arange(len(y), dtype=np.int64), 0)]
    cnt = 1
    while stack:
        nid, idx, d = stack.pop()
        bc = np.bincount(y[idx], minlength=C)
        if d >= MAXD or cnt + 2 > NT or bc.max() == len(idx):
            cls[nid] = int(np.argmax(bc))  # first max => smallest class on ties
            continue
        placed = False
        for _ in range(RETRIES):
            f = int(rng.integers(X.shape[1]))
            v = X[idx, f]
            lo, hi = int(v.min()), int(v.max())
            if lo >= hi:
                continue
            m = float(rng.uniform(lo, hi))
            mask = v.astype(np.int32) <= np.int32(np.round(m * 2) / 2) if False else v <= m
            if mask.all() or not mask.any():
                continue
            feat[nid] = f
            thr[nid] = np.float32(m)
            left[nid] = cnt
            right[nid] = cnt + 1
            stack.append((cnt, idx[mask], d + 1))
            stack.append((cnt + 1, idx[~mask], d + 1))
            cnt += 2
            placed = True
            break
        if not placed:
            cls[nid] = int(np.argmax(bc))
    return feat, thr, left, right, cls


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)
    out = struct.pack("<4i", MAGIC, NTREES, NT, C)
    for _ in range(NTREES):
        feat, thr, left, right, cls = build_tree(X, y, C, rng)
        out += (feat.astype("<i4").tobytes() + thr.astype("<f4").tobytes() +
                left.astype("<i4").tobytes() + right.astype("<i4").tobytes() +
                cls.astype("<i4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-xtr: Extra-Trees voter. ./infer weights.bin in.rec N
 * Weights: int32 magic 0x31525458, T, NT, C; then T*NT nodes of 20 bytes:
 * feat int32 (-1 = leaf), thresh float32, left int32, right int32, cls int32.
 * Each record: d bytes; each tree votes; argmax (first max wins) emitted as one byte. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31525458) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t T = hd[1], NT = hd[2], C = hd[3];
    if (T < 1 || T > 4096 || NT < 1 || C < 1 || C > 256 ||
        nw != 16 + 20L * T * NT) { fprintf(stderr, "bad weights size\n"); return 3; }
    const unsigned char *base = (const unsigned char *)(hd + 4);
    int d = -1;
    /* infer d from first record at run time; but must be consistent: peek first record header */
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int *votes = malloc(sizeof(int) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (d < 0) d = (int)k;
        if ((int)k != d) { fprintf(stderr, "item %ld length mismatch\n", i); return 3; }
        memset(votes, 0, sizeof(int) * C);
        for (int32_t t = 0; t < T; t++) {
            const unsigned char *tr = base + (long)t * NT * 20;
            int32_t node = 0;
            for (;;) {
                int32_t feat, left, right, cls;
                float thr;
                memcpy(&feat, tr + (long)node * 20, 4);
                if (feat < 0) { memcpy(&cls, tr + (long)node * 20 + 16, 4); votes[cls]++; break; }
                memcpy(&thr, tr + (long)node * 20 + 4, 4);
                memcpy(&left, tr + (long)node * 20 + 8, 4);
                memcpy(&right, tr + (long)node * 20 + 12, 4);
                float v = (float)xi[feat];
                node = (v <= thr) ? left : right;
                if (node < 0 || node >= NT) { break; } /* defensive; never happens with our trees */
            }
        }
        int best = 0;
        for (int c = 1; c < C; c++) if (votes[c] > votes[best]) best = c;
        unsigned char ob = (unsigned char)best;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&ob, 1, 1, stdout);
    }
    return 0;
}
```