```hypothesis
Family: label-rfmask — a probabilistic random forest whose every internal node is serialized as a
256-byte side mask over the raw byte value (ordinal: bin<=threshold; categorical: random category
subset), so inference is one table lookup + branch per node visited — no float work until leaf
accumulation. The card already gives 255 quantile bins for ordinals and category indices for
categoricals, so byte-indexed masks are exactly the right split representation and need no
re-binning at run time. Probabilistic leaf averaging over 64 bootstrap trees should land within
noise of label-gbdt (~0.86) while visiting ~64x10 mask nodes per item, well under gbdt's 7570
Ir/item and with no threshold comparisons on floats in the hot loop. Fail signal: dev accuracy
below label-linear (0.8524), or accuracy ~gbdt but Ir/item not below ~5000 — then the mask-LUT
traversal is not cheaper and the family adds nothing over label-gbdt.
```
```python
"""label-rfmask: random forest for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single process)
Each internal node splits on one byte column via a 256-entry side mask (ordinal: byte <= threshold;
categorical: random subset of training categories). Probabilistic leaves averaged over bootstrap trees.
Weights: int32 magic 0x52464C31, d, n_trees, C; per tree: int32 n_nodes, then nodes of
{u8 col, u8 is_leaf, i32 left, i32 right, i32 leaf_id, 256 x u8 mask} (270 bytes); then
int32 n_leaves and float32[C] class probabilities per leaf."""
import json, struct, sys

import numpy as np

NTREES, MAXDEPTH, MINLEAF, NFEAT, SEED = 64, 14, 20, 4, 1
MAGIC = 0x52464C31


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d, C = card["input"]["bytes"], card["classes"]
    types = card["input"]["types"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    leaves, trees = [], []
    nf = min(NFEAT, d)

    def grow(idxs, depth, nodes):
        nid = len(nodes)
        nodes.append(None)
        cnt = np.bincount(y[idxs], minlength=C).astype(np.float64)
        parent_g = 1.0 - (cnt ** 2).sum() / idxs.size ** 2
        best = None
        if depth < MAXDEPTH and idxs.size >= 2 * MINLEAF and cnt.max() < idxs.size:
            for j in rng.choice(d, nf, replace=False):
                v = X[idxs, j]
                if types[j] == "ordinal":
                    h = np.bincount(v.astype(np.int32) * C + y[idxs],
                                    minlength=256 * C).reshape(256, C).astype(np.float64)
                    cs = np.cumsum(h, axis=0)
                    left, right = cs[:-1], cs[-1] - cs[:-1]
                    nl, nr = left.sum(1), right.sum(1)
                    ok = (nl >= MINLEAF) & (nr >= MINLEAF)
                    if not ok.any():
                        continue
                    gl = 1.0 - (left ** 2).sum(1) / np.maximum(nl, 1.0) ** 2
                    gr = 1.0 - (right ** 2).sum(1) / np.maximum(nr, 1.0) ** 2
                    imp = (gl * nl + gr * nr) / idxs.size
                    imp[~ok] = np.inf
                    t = int(np.argmin(imp))
                    if best is None or imp[t] < best[0]:
                        mask = np.zeros(256, np.uint8)
                        mask[:t + 1] = 1
                        best = (imp[t], j, mask)
                else:
                    u = np.unique(v)
                    if u.size < 2:
                        continue
                    r = rng.random(u.size) < 0.5
                    if r.all() or not r.any():
                        continue
                    inl = r[np.searchsorted(u, v)]
                    cl = np.bincount(y[idxs[inl]], minlength=C).astype(np.float64)
                    cr = np.bincount(y[idxs[~inl]], minlength=C).astype(np.float64)
                    if cl.sum() < MINLEAF or cr.sum() < MINLEAF:
                        continue
                    imp = ((1.0 - (cl ** 2).sum() / cl.sum() ** 2) * cl.sum()
                           + (1.0 - (cr ** 2).sum() / cr.sum() ** 2) * cr.sum()) / idxs.size
                    if best is None or imp < best[0]:
                        mask = np.zeros(256, np.uint8)
                        mask[u[r]] = 1
                        best = (imp, j, mask)
        if best is None or best[0] >= parent_g - 1e-12:
            lid = len(leaves)
            leaves.append((cnt / cnt.sum()).astype("<f4"))
            nodes[nid] = [0, 1, -1, -1, lid, np.zeros(256, np.uint8)]
            return
        _, j, mask = best
        nodes[nid] = [j, 0, -1, -1, -1, mask]
        sel = mask[X[idxs, j]].astype(bool)
        nodes[nid][2] = grow(idxs[sel], depth + 1, nodes)
        nodes[nid][3] = grow(idxs[~sel], depth + 1, nodes)

    for _ in range(NTREES):
        nodes = []
        grow(rng.integers(0, n, n), 0, nodes)
        trees.append(nodes)
    out = struct.pack("<4i", MAGIC, d, NTREES, C)
    for nodes in trees:
        out += struct.pack("<i", len(nodes))
        for j, lf, l, r, lid, mask in nodes:
            out += struct.pack("<BBiii", j, lf, l, r, lid) + mask.tobytes()
    out += struct.pack("<i", len(leaves))
    for lp in leaves:
        out += lp.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-rfmask: random forest with 256-byte side-mask nodes; ./infer weights.bin in.rec N
 * Node layout (270 bytes): u8 col, u8 is_leaf, i32 left, i32 right, i32 leaf_id, mask[256]
 * (mask at offset 14; mask[v]!=0 -> left child). Output: one byte per record, the argmax
 * class of the averaged leaf distributions (first max wins). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NODE 270
#define MOFF 14
#define MAGIC 0x52464C31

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

static int32_t rd32(const unsigned char *p) { int32_t v; memcpy(&v, p, 4); return v; }

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *W = slurp(argv[1], &nw);
    if (nw < 20 || rd32(W) != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = rd32(W + 4), NT = rd32(W + 8), C = rd32(W + 12);
    if (d < 1 || d > 256 || NT < 1 || NT > 4096 || C < 1 || C > 256) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long *base = malloc(sizeof(long) * NT);
    pos = 16;
    for (int t = 0; t < NT; t++) {
        if (pos + 4 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        int32_t nn = rd32(W + pos); pos += 4;
        if (nn < 1 || pos + (long)nn * NODE > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        base[t] = pos; pos += (long)nn * NODE;
    }
    if (pos + 4 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
    long nlv = rd32(W + pos); pos += 4;
    if (nlv < 1 || nlv > 100000000L || pos + nlv * C * 4 != nw) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    long leaves = pos;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float acc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = 0.0f;
        for (int t = 0; t < NT; t++) {
            const unsigned char *nd = W + base[t];
            int guard = 0;
            for (;;) {
                if (nd[1]) {
                    const unsigned char *lp = W + leaves + (long)rd32(nd + 12) * C * 4;
                    for (int c = 0; c < C; c++) {
                        float f; memcpy(&f, lp + 4 * c, 4);
                        acc[c] += f;
                    }
                    break;
                }
                if (++guard > 64) { fprintf(stderr, "bad tree\n"); return 3; }
                int nxt = nd[MOFF + xi[nd[0]]] ? rd32(nd + 4) : rd32(nd + 8);
                if (nxt < 0 || base[t] + (long)nxt * NODE + NODE > nw) {
                    fprintf(stderr, "bad node\n"); return 3;
                }
                nd = W + base[t] + (long)nxt * NODE;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```