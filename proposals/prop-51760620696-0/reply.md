```hypothesis
Family: label-rf — a deterministic bagged random forest of axis-aligned threshold trees on the raw 0..16 pixel counts
(new: no existing family is a bootstrap-aggregated tree ensemble; label-gbdt is boosting, label-wisard is weightless LUTs).
Why it should do well: optdigits is nearly separable by pixel-threshold rules; averaging 200 low-variance random trees
typically lands at 0.97–0.98 on this dataset, i.e. matching label-gbdt (0.9791) while inference is only ~depth-limited
comparisons per tree (~10–15k Ir/item vs gbdt's 41743), and bagging decorrelates errors so failures should partly
complement the existing parts. Training is pure numpy bootstrap + random-feature gini splits, fully seeded, well under
the 20 min / 8 GiB limits; no hyperparameter search needed so no tuning-split dependence.
What would show it does not: dev accuracy meaningfully below 0.9791, or cost per item not clearly below label-gbdt's.
```
```python
"""label-rf: deterministic bagged random forest for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (seed 1, single thread, numpy only)
Weights: int32 magic 0x52464C31, d, T; then per tree: int32 nnodes, then per node
int32 feat, int32 thr, int32 left, int32 right, uint8 cls (left=right=-1 for leaves, cls set for leaves)."""
import json, struct, sys

import numpy as np

NTREES, MTRY, MAXDEPTH, MINLEAF, SEED = 200, 8, 12, 3, 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def best_split(Xn, yn, feats, C, rng):
    n = len(yn)
    if n < 2 * MINLEAF or len(np.unique(yn, axis=0)) == 1:
        return None
    tot = np.bincount(yn, minlength=C).astype(np.float64)
    onehot = np.eye(C, dtype=np.float64)
    best = None
    for f in rng.choice(feats, size=min(MTRY, len(feats)), replace=False):
        v = Xn[:, f]
        order = np.argsort(v, kind="stable")
        vs, ys = v[order], yn[order]
        ch = np.nonzero(vs[1:] != vs[:-1])[0]
        if len(ch) == 0:
            continue
        cs = np.cumsum(onehot[ys], axis=0)[ch]
        nl = (ch + 1).astype(np.float64)
        nr = n - nl
        if np.any(nl < MINLEAF) or np.any(nr < MINLEAF):
            ok = (nl >= MINLEAF) & (nr >= MINLEAF)
            if not np.any(ok):
                continue
            cs, nl, nr, ch, ok = cs[ok], nl[ok], nr[ok], ch[ok], None
        gl = 1.0 - ((cs / nl[:, None]) ** 2).sum(axis=1)
        gr = 1.0 - (((tot - cs) / nr[:, None]) ** 2).sum(axis=1)
        score = (nl * gl + nr * gr) / n
        b = int(np.argmin(score))
        thr = (int(vs[ch[b]]) + int(vs[ch[b] + 1])) // 2
        cand = (score[b], int(f), thr)
        if best is None or cand[0] < best[0]:
            best = cand
    return None if best is None else (best[1], best[2])


def build_tree(X, y, C, rng):
    nodes = []
    d = X.shape[1]

    def rec(idx, depth):
        cls = int(np.bincount(y[idx], minlength=C).argmax())
        nid = len(nodes)
        nodes.append([0, 0, -1, -1, cls])
        if depth >= MAXDEPTH:
            return nid
        sp = best_split(X[idx], y[idx], np.arange(d), C, rng)
        if sp is None:
            return nid
        f, thr = sp
        m = X[idx, f] <= thr
        li = idx[m]
        ri = idx[~m]
        if len(li) < MINLEAF or len(ri) < MINLEAF:
            return nid
        nodes[nid][0], nodes[nid][1] = f, thr
        nodes[nid][2] = rec(li, depth + 1)
        nodes[nid][3] = rec(ri, depth + 1)
        return nid

    rec(np.arange(len(y)), 0)
    return nodes


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    rng = np.random.default_rng(SEED)
    trees = []
    for _ in range(NTREES):
        boot = rng.integers(0, n, size=n)
        trees.append(build_tree(X, y, C, rng))
    out = struct.pack("<3i", 0x52464C31, d, NTREES)
    for nodes in trees:
        arr = np.array(nodes, dtype=np.int64)
        out += struct.pack("<i", len(nodes))
        out += arr[:, 0].astype("<i4").tobytes() + arr[:, 1].astype("<i4").tobytes()
        out += arr[:, 2].astype("<i4").tobytes() + arr[:, 3].astype("<i4").tobytes()
        out += arr[:, 4].astype(np.uint8).tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rf inference: ./infer weights.bin in.rec N
 * Random-forest vote; output one byte = argmax class (first max wins). Format: see train.py. */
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

static int32_t rd_i32(const unsigned char *b, long *o) {
    int32_t v = (int32_t)((uint32_t)b[*o] | (uint32_t)b[*o + 1] << 8 | (uint32_t)b[*o + 2] << 16 |
                          (uint32_t)b[*o + 3] << 24);
    *o += 4;
    return v;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    long o = 0;
    if (nw < 12 || rd_i32(w, &o) != 0x52464C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d = rd_i32(w, &o), T = rd_i32(w, &o);
    if (d < 1 || T < 1) { fprintf(stderr, "bad weights\n"); return 3; }
    /* validate exact structure */
    long q = o;
    for (int32_t t = 0; t < T; t++) {
        if (q + 4 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        int32_t nn = rd_i32(w, &q);
        if (nn < 1 || q + 17L * nn > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        q += 17L * nn;
    }
    if (q != nw) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int *votes = calloc(256, sizeof(int));
    if (!votes) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(votes, 0, sizeof(int) * 256);
        long c = o;
        for (int32_t t = 0; t < T; t++) {
            int32_t nn = rd_i32(w, &c);
            int32_t node = 0;
            while (1) {
                long nb = c + 17L * (long)node;
                int32_t feat = rd_i32(w, &nb); /* sequential layout; walk with offsets */
                int32_t thr = rd_i32(w, &nb);
                int32_t left = rd_i32(w, &nb);
                int32_t right = rd_i32(w, &nb);
                unsigned char cls = w[nb];
                if (left < 0 || right < 0) { votes[cls]++; break; }
                node = (xi[feat] <= thr) ? left : right;
                if (node < 0 || node >= nn) { fprintf(stderr, "bad tree\n"); return 3; }
            }
            c += 17L * (long)nn;
        }
        unsigned char best = 0;
        for (int cl = 1; cl < 256; cl++) if (votes[cl] > votes[best]) best = (unsigned char)cl;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```