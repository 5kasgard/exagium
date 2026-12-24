```hypothesis
Family: label-forest — a bagged random forest of shallow binary trees over raw byte features.
Why it should do well: optdigits is near-linearly/tree-separable (GBDT gets 0.9791 with trees), and a forest of
80 shallow trees averages away the variance of single trees, typically matching or beating boosted depth-limited
trees on small clean multiclass data. Inference walks ≤80 trees of depth ≤12 (~hundreds of integer compares),
so cost per item should be well under GBDT's 41743 Ir/item, giving a match-or-beat at lower cost.
Fully deterministic: one fixed seed, bootstrap via numpy default_rng, ties broken by first feature tried.
What would show it does not: dev accuracy below label-gbdt's 0.9791 with no cost win, or below the
label-linear 0.9613 level (i.e., bagging adds nothing over one tree here), would falsify the hypothesis.
```

```python
"""Random-forest family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
NTREES bootstrap trees, MTRY random features per split, splits on x <= thr (thr from data), Gini gain,
leaves hold class probabilities. Weights format: 4-byte magic "FRST", int32 ntrees, d, C; per tree:
int32 nnodes, then per node in pre-order: int32 feat (-1 = leaf), int32 thr, int32 left, int32 right,
and if leaf, C float32 class probabilities. Children are subtree node indices; node 0 is the root."""
import json, struct, sys

import numpy as np

NTREES, MAXDEPTH, MINLEAF, MTRY, SEED = 80, 12, 3, 8, 1
MAGIC = b"FRST"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_tree(rng, X, y, idx, d, C):
    feat, thr, left, right, probs = [], [], [], [], []

    def rec(idxs, depth):
        yl = y[idxs]
        counts = np.bincount(yl, minlength=C).astype(np.float64)
        if depth >= MAXDEPTH or len(idxs) < 2 * MINLEAF or (counts > 0).sum() == 1:
            feat.append(-1); thr.append(0); left.append(-1); right.append(-1)
            probs.append((counts / len(idxs)).astype(np.float32))
            return
        parent = 1.0 - ((counts / len(idxs)) ** 2).sum()
        best_gain, best_f, best_t, best_i = 0.0, -1, 0, 0
        for f in rng.choice(d, MTRY, replace=False):
            col = X[idxs, f]
            uv, inv = np.unique(col, return_inverse=True)
            if len(uv) < 2:
                continue
            ch = np.zeros((len(uv), C), np.int64)
            np.add.at(ch, (inv, yl), 1)
            cum = ch.cumsum(axis=0)[:-1]
            nl = cum.sum(axis=1)
            gl = 1.0 - (cum / nl[:, None] ** 1).reshape(len(uv) - 1, C).pow(2).sum(1) if False else \
                1.0 - ((cum / nl[:, None]) ** 2).sum(axis=1)
            nr = len(idxs) - nl
            gr = 1.0 - ((ch.cumsum(axis=0)[1:] * 0 + (ch.sum(0) - cum)) / nr[:, None]) ** 2 \
                .reshape(len(uv) - 1, C).sum(axis=1) if False else \
                1.0 - (((ch.sum(axis=0) - cum) / nr[:, None]) ** 2).sum(axis=1)
            imp = (gl * nl + gr * nr) / len(idxs)
            i = int(np.argmin(imp))
            gain = parent - imp[i]
            if gain > best_gain + 1e-12:
                best_gain, best_f, best_t, best_i = gain, int(f), int(uv[i]), i
        if best_f < 0:
            feat.append(-1); thr.append(0); left.append(-1); right.append(-1)
            probs.append((counts / len(idxs)).astype(np.float32))
            return
        col = X[idxs, best_f]
        li = idxs[col <= best_t]
        ri = idxs[col > best_t]
        if len(li) == 0 or len(ri) == 0:
            feat.append(-1); thr.append(0); left.append(-1); right.append(-1)
            probs.append((counts / len(idxs)).astype(np.float32))
            return
        node = len(feat)
        feat.append(best_f); thr.append(best_t); left.append(-1); right.append(-1); probs.append(None)
        left[node] = rec(li, depth + 1)
        right[node] = rec(ri, depth + 1)
        return node

    rec(idx, 0)
    return feat, thr, left, right, probs


def main():
    card = json.load(open(sys.argv[1]))
    d, C = card["input"]["bytes"], card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    rng = np.random.default_rng(SEED)
    out = struct.pack("<4s3i", MAGIC, NTREES, d, C)
    for _ in range(NTREES):
        idx = rng.integers(0, n, n)
        feat, thr, left, right, probs = build_tree(rng, X, y, idx, d, C)
        out += struct.pack("<i", len(feat))
        for i in range(len(feat)):
            out += struct.pack("<4i", feat[i], thr[i], left[i], right[i])
            if feat[i] == -1:
                out += probs[i].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Random-forest inference: ./infer weights.bin in.rec N
 * Weights format: see train.py ("FRST" header, per-tree node arrays, leaf float32[C] probs inline). */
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

typedef struct { int32_t feat, thr, left, right; const float *p; } Node;

static int32_t g32(const unsigned char *b, long *cur, long end) {
    if (*cur + 4 > end) { fprintf(stderr, "bad weights\n"); exit(3); }
    int32_t v = (int32_t)((uint32_t)b[*cur] | (uint32_t)b[*cur + 1] << 8 |
                          (uint32_t)b[*cur + 2] << 16 | (uint32_t)b[*cur + 3] << 24);
    *cur += 4;
    return v;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    long cur = 0;
    if (nw < 16 || memcmp(w, "FRST", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    cur = 4;
    int32_t nt = g32(w, &cur, nw), d = g32(w, &cur, nw), C = g32(w, &cur, nw);
    if (nt < 1 || nt > 4096 || d < 1 || d > 65536 || C < 1 || C > 256) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    Node **trees = malloc(sizeof(Node *) * nt);
    if (!trees) return 3;
    for (int32_t t = 0; t < nt; t++) {
        int32_t nn = g32(w, &cur, nw);
        if (nn < 1 || nn > (1 << 20)) { fprintf(stderr, "bad weights\n"); return 3; }
        Node *nd = malloc(sizeof(Node) * nn);
        float *pb = malloc(sizeof(float) * (long)nn * C);
        if (!nd || !pb) return 3;
        for (int32_t i = 0; i < nn; i++) {
            nd[i].feat = g32(w, &cur, nw);
            nd[i].thr = g32(w, &cur, nw);
            nd[i].left = g32(w, &cur, nw);
            nd[i].right = g32(w, &cur, nw);
            nd[i].p = NULL;
            if (nd[i].feat == -1) {
                if (nd[i].left != -1 || nd[i].right != -1 || *cur + 4L * C > nw) {
                    fprintf(stderr, "bad weights\n"); return 3;
                }
                memcpy(pb + (long)i * C, w + cur, 4L * C);
                cur += 4L * C;
                nd[i].p = pb + (long)i * C;
            } else if (nd[i].left < 0 || nd[i].left >= nn || nd[i].right < 0 || nd[i].right >= nn ||
                       nd[i].thr < 0 || nd[i].thr > 255 || nd[i].feat < 0 || nd[i].feat >= d) {
                fprintf(stderr, "bad weights\n"); return 3;
            }
        }
        trees[t] = nd;
    }
    if (cur != nw) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *s = malloc(sizeof(float) * C);
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) s[c] = 0.0f;
        for (int32_t t = 0; t < nt; t++) {
            const Node *nd = trees[t];
            int32_t node = 0;
            while (nd[node].feat != -1)
                node = (xi[nd[node].feat] <= (unsigned char)nd[node].thr) ? nd[node].left : nd[node].right;
            const float *p = nd[node].p;
            for (int c = 0; c < C; c++) s[c] += p[c];
        }
        best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```