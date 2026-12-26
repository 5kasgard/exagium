```hypothesis
Family: label-extratrees — an extremely randomized tree ensemble (Geurts et al. 2006) for fixed-size byte label tasks. 100 fully-grown depth-12 extra-trees on all 2867 samples: at each node, 8 random features each get one random threshold from the observed value range, and the feature with lowest weighted Gini is kept. Trees are averaged as soft class-count votes; argmax, first max wins.
Why it should do well: optdigits is near-perfectly separable by axis-aligned pixel-threshold rules, extra-trees with many low-bias randomized voters typically reach 0.975-0.985 here (comparable to or above gradient boosting, whose boosting variance reduction is not needed on this easy problem), while inference is only integer feature-threshold comparisons plus one 10-float leaf-vector add per tree — far below gbdt's 41743 Ir/item and likely below mlp16's 8686 Ir/item at similar accuracy.
Training is fully vectorized numpy (per-node one bincount + cumsum over 8x17xC histograms), deterministic seed 1, single process, well inside 20 min.
Result that would show it does not: dev accuracy under 0.97 (worse than label-mlp16), or accuracy matched but Ir/item above ~41743, meaning the deep-ensemble inference is not actually cheaper than boosting.
```

```python
"""Extra-Trees family for any label task with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single process)
Extremely randomized trees (Geurts et al. 2006): per node sample K random features, one random threshold
per feature from the observed value range, keep the feature/threshold with lowest weighted Gini. NT soft-voted
trees, averaged class counts, argmax (first max wins). Weights: int32 magic 0x58545231, NT, C, d; then per
tree: int32 node count, then nodes of [feat i32 (-1=leaf), left i32, right i32, thr f32 (split x <= thr),
counts C f32]. Fully vectorized numpy induction; seed 1 => byte-identical weights on retrain."""
import json, struct, sys

import numpy as np

MAGIC = 0x58545231
NT, MAXD, MINN, K, SEED = 100, 12, 2, 8, 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    rng = np.random.default_rng(SEED)
    trees = []
    for _ in range(NT):
        nodes = []

        def build(idx, depth):
            counts = np.bincount(y[idx], minlength=C).astype(np.float64)
            node = [-1, -1, -1, 0.0, counts]
            i = len(nodes)
            nodes.append(node)
            m = len(idx)
            if depth < MAXD and m >= MINN and int((counts > 0).sum()) > 1:
                feats = rng.choice(d, K, replace=False)
                XS = X[idx][:, feats].astype(np.int32)
                lo, hi = XS.min(0), XS.max(0)
                ok = lo < hi
                span = np.where(ok, hi - lo, 1)
                cuts = lo + rng.integers(0, span)          # left child = value <= cut
                flat = ((XS + np.arange(K) * 17) * C + y[idx][:, None]).ravel()
                h = np.bincount(flat, minlength=K * 17 * C).reshape(K, 17, C).astype(np.float64)
                cs = np.cumsum(h, axis=1)                  # cs[k,c] = class counts of values <= c
                cl = cs[np.arange(K), cuts]
                nl = cl.sum(1)
                nr = m - nl
                pl = cl / np.maximum(nl, 1)[:, None]
                pr = (counts - cl) / np.maximum(nr, 1)[:, None]
                imp = nl * (1.0 - (pl * pl).sum(1)) + nr * (1.0 - (pr * pr).sum(1))
                imp = np.where(ok & (nl > 0) & (nr > 0), imp, np.inf)
                b = int(np.argmin(imp))
                if np.isfinite(imp[b]):
                    mask = XS[:, b] <= cuts[b]
                    li = build(idx[mask], depth + 1)
                    ri = build(idx[~mask], depth + 1)
                    node[0], node[1], node[2], node[3] = int(feats[b]), li, ri, float(cuts[b]) + 0.5
            return i

        build(np.arange(n), 0)
        trees.append(nodes)
    out = struct.pack("<4i", MAGIC, NT, C, d)
    for nodes in trees:
        out += struct.pack("<i", len(nodes))
        for f, l, r, t, c in nodes:
            out += struct.pack("<3if", f, l, r, t) + c.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Extra-Trees soft-vote classifier for label tasks with fixed-size byte items: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Weights: int32 magic 0x58545231, NT, C, d; per tree: int32 node count, then nodes of
 * [feat i32 (-1=leaf), left i32, right i32, thr f32, counts C f32] (node bytes = 16 + 4C). */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x58545231) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nT = hd[1], C = hd[2], d = hd[3];
    if (nT < 1 || nT > 4096 || C < 1 || C > 256 || d < 1 || d > 65536) { fprintf(stderr, "bad weights\n"); return 3; }
    size_t ns = 16 + 4 * (size_t)C;
    long tstart[4096]; int32_t tn[4096];
    long p = 16;
    for (int32_t t = 0; t < nT; t++) {
        if (p + 4 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        int32_t nn; memcpy(&nn, (unsigned char *)hd + p, 4); p += 4;
        if (nn < 1 || p + (long)nn * (long)ns > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        const unsigned char *base = (unsigned char *)hd + p;
        for (int32_t i = 0; i < nn; i++) {
            int32_t f, l, r; memcpy(&f, base + (size_t)i * ns, 4);
            memcpy(&l, base + (size_t)i * ns + 4, 4); memcpy(&r, base + (size_t)i * ns + 8, 4);
            if (f != -1 && (f < 0 || f >= d)) { fprintf(stderr, "bad node\n"); return 3; }
            if (f != -1 && (l < 0 || l >= nn || r < 0 || r >= nn)) { fprintf(stderr, "bad node\n"); return 3; }
        }
        tstart[t] = p; tn[t] = nn; p += (long)nn * (long)ns;
    }
    if (p != nw) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * (size_t)C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = 0.0f;
        for (int32_t t = 0; t < nT; t++) {
            const unsigned char *base = (unsigned char *)hd + tstart[t];
            int32_t cur = 0;
            for (;;) {
                const unsigned char *nd = base + (size_t)cur * ns;
                int32_t f; memcpy(&f, nd, 4);
                if (f < 0) break;
                int32_t l, r; memcpy(&l, nd + 4, 4); memcpy(&r, nd + 8, 4);
                float thr; memcpy(&thr, nd + 12, 4);
                cur = (float)xi[f] <= thr ? l : r;
            }
            const float *cnt = (const float *)(base + (size_t)cur * ns + 16);
            for (int c = 0; c < C; c++) acc[c] += cnt[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```