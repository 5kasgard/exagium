```hypothesis
Family: label-rf — a bagged random forest over the card's byte features (ordinal bins and category
indices are already discrete 0..255, so each feature is a 256-bucket histogram; splits are evaluated
on bucket boundaries with Gini impurity, exactly like a histogram GBDT but with bootstrap + random
feature subsets and majority voting).
Why it should do well: Adult is the classic setting where variance-reduced ensembles of shallow
trees match or beat boosting (label-gbdt 0.8664); RF needs only ~depth-9 trees and no second pass,
so per item it is one short tree walk per tree (~48 walks, few branches, no float math) — likely
under label-gbdt's 7570 Ir/item. Determinism: seed-1 numpy Generator, fixed BFS node order.
Falsification: if dev accuracy stays below 0.8664 (or accuracy parity is not achieved below
~7500 Ir/item), bagging does not help on this task and the family should be dropped; if weights
are not byte-reproducible under `reproduce`, the gate fails outright.
```

```python
"""label-rf: histogram random forest for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features are byte-valued (0..255) by construction of the card; splits are evaluated on 256-bucket
histograms with Gini impurity. Trees are grown by bootstrap + random feature subsets (BFS order,
fixed RNG stream) and combined by majority vote.
Weights format: int32 magic 0x31534652, d, C, nTrees; then per tree: int32 nNodes, followed by
nNodes * 5 int32: [feat(-1 = leaf), thr, left, right, class]."""
import json, struct, sys

import numpy as np

NTREES, MAXDEPTH, MINSPLIT, MINLEAF, NFEAT, SEED = 48, 9, 32, 8, 4, 1
MAGIC = 0x31534652  # "RFS1"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_tree(X, y, rng, C):
    n, d = X.shape
    nodes = []
    queue = [(np.arange(n), 0, -1, 0)]  # (sample idx, depth, parent node id, side)
    qi = 0
    while qi < len(queue):
        idx, depth, parent, side = queue[qi]
        qi += 1
        nid = len(nodes)
        if parent >= 0:
            nodes[parent][2 + side] = nid
        total = np.bincount(y[idx], minlength=C)
        cls = int(np.argmax(total))  # ties: smallest class index
        feat, thr, lidx, ridx = -1, 0, None, None
        if len(idx) >= MINSPLIT and depth < MAXDEPTH and (total > 0).sum() > 1:
            tot = total.astype(np.float64)
            g0 = 1.0 - (tot ** 2).sum() / len(idx) ** 2
            best, bf, bt = 0.0, -1, -1
            for f in rng.choice(d, NFEAT, replace=False):
                v = X[idx, f].astype(np.int64)
                bc = np.bincount(v * C + y[idx], minlength=256 * C).reshape(256, C).astype(np.float64)
                occ = bc.sum(1)
                val = np.flatnonzero(occ > 0)
                if len(val) < 2:
                    continue
                t = val[:-1]  # split "value <= t" at observed bucket boundaries
                L = bc.cumsum(0)[t]
                nl = occ[t].astype(np.float64)
                nr = len(idx) - nl
                R = tot - L
                gL = 1.0 - (L ** 2).sum(1) / nl ** 2
                gR = 1.0 - (R ** 2).sum(1) / nr ** 2
                gain = g0 - (nl * gL + nr * gR) / len(idx)
                i = int(np.argmax(gain))
                if gain[i] > best:
                    best, bf, bt = gain[i], int(f), int(t[i])
            if bf >= 0:
                m = X[idx, bf] <= bt
                lidx, ridx = idx[m], idx[~m]
                if len(lidx) >= MINLEAF and len(ridx) >= MINLEAF:
                    feat, thr = bf, bt
        nodes.append([feat, thr, -1, -1, cls])
        if feat >= 0:
            queue.append((lidx, depth + 1, nid, 0))
            queue.append((ridx, depth + 1, nid, 1))
    return nodes


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C, d = card["classes"], card["input"]["bytes"]
    rng = np.random.default_rng(SEED)
    trees = []
    for _ in range(NTREES):
        boot = rng.integers(0, len(y), len(y))
        trees.append(build_tree(X[boot], y[boot], rng, C))
    out = struct.pack("<4i", MAGIC, d, C, len(trees))
    for nodes in trees:
        out += struct.pack("<i", len(nodes))
        out += np.array(nodes, dtype=np.int32).astype("<i4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rf: histogram random forest, ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the majority-vote class
 * (ties: smallest class index). Format: see train.py. */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, hd, hC, hT;
    memcpy(&magic, wb, 4); memcpy(&hd, wb + 4, 4); memcpy(&hC, wb + 8, 4); memcpy(&hT, wb + 12, 4);
    if (magic != 0x31534652 || hd < 1 || hd > 256 || hC < 1 || hC > 256 || hT < 1 || hT > 4096) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    int d = hd, C = hC, nt = hT;
    long *tn = malloc(sizeof(long) * nt);
    const int32_t **tb = malloc(sizeof(void *) * nt);
    long off = 16;
    for (int t = 0; t < nt; t++) {
        if (off + 4 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        int32_t nn; memcpy(&nn, wb + off, 4); off += 4;
        if (nn < 1 || off + 20L * nn > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        tb[t] = (const int32_t *)(wb + off); tn[t] = nn; off += 20L * nn;
    }
    if (off != nw) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    uint32_t votes[256];
    unsigned char best;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(votes, 0, sizeof(uint32_t) * C);
        for (int t = 0; t < nt; t++) {
            const int32_t *nd = tb[t];
            int32_t cur = 0;
            while (1) {
                if (cur < 0 || cur >= tn[t]) { fprintf(stderr, "bad tree\n"); return 3; }
                int32_t f = nd[cur * 5];
                if (f < 0) break;
                if (f >= d) { fprintf(stderr, "bad feature\n"); return 3; }
                cur = xi[f] <= (uint32_t)nd[cur * 5 + 1] ? nd[cur * 5 + 2] : nd[cur * 5 + 3];
            }
            int32_t c = nd[cur * 5 + 4];
            if (c < 0 || c >= C) { fprintf(stderr, "bad class\n"); return 3; }
            votes[c]++;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (votes[c] > votes[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```