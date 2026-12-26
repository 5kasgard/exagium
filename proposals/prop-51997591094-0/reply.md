```hypothesis
Family: label-ebm — a cyclic gradient-boosted additive model (GA2M / EBM style). Each raw byte bin
(256 values) gets its own learned log-odred contribution via a per-feature lookup table (logistic loss,
Newton bin updates with smoothing); after a warm-up, the top 24 column pairs (by residual gain on
16x16 folded bins) get pairwise tables. Why it should do well: Adult's signal is largely low-order
interactions (age x hours, education x occupation); an EBM captures the same terms GBDT finds but its
model is exactly the table structure the harness already runs fast — inference is ~38 table lookups and
adds, comparable to label-linear (~60 ns/item), while accuracy should approach label-gbdt (literature:
EBMs match GBDT within ~0.005 on Adult). Falsification: if dev accuracy lands below ~0.855 (i.e. no
better than label-linear/mlp16) the pairwise terms are not paying for themselves and the family fails
its goal. Hyperparameters are fixed constants (no data-dependent tuning, so no tuning-split pass is
needed); training is pure deterministic numpy bincounts, far inside the 20-minute budget.
```

```python
"""label-ebm: cyclic-boosted additive model (EBM/GA2M) for binary label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed-free, single thread)
Each of the d byte columns gets a float64 table over its 256 possible values; a bias term is a 1-bin
table. Logistic loss, per-feature cyclic Newton updates: upd = -G/(H+reg), shrunk by SHRINK, applied to
the table and to the running scores F. After WARM mains-only cycles, candidate pairs are scored by
residual gain on SHIFT-folded 16x16 bins (deterministic tie-break by index) and the top N_PAIRS get
pairwise tables trained in joint cycles. Weights file: int32 magic 0x45424D31, d, n_pairs, shift;
float32 mains[d][256]; float32 bias; then per pair: int32 j1, j2, float32 table[256] (folded bins)."""
import json, struct, sys

import numpy as np

SHIFT = 4            # 256 bins -> 16x16 folded bins for pairwise terms
WARM, EPOCHS = 10, 40
REG_MAIN, REG_PAIR = 5.0, 30.0
SHRINK = 0.5
N_PAIRS = 24
MAGIC = 0x45424D31


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def step(col, y, F, table, reg, shrink):
    p = 1.0 / (1.0 + np.exp(-F))
    g = p - y
    h = p * (1.0 - p) + 1e-6
    B = table.shape[0]
    G = np.bincount(col, weights=g, minlength=B)[:B]
    H = np.bincount(col, weights=h, minlength=B)[:B]
    upd = -G / (H + reg)
    F += shrink * upd[col]
    table += shrink * upd


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = len(y)
    pos = float(y.mean())
    F = np.full(n, np.log(pos / (1.0 - pos)))

    cols = [X[:, j].astype(np.intp) for j in range(d)] + [np.zeros(n, dtype=np.intp)]
    mains = [np.zeros(256) for _ in range(d)]
    bias = np.zeros(1)
    for _ in range(WARM):
        for j in range(d):
            step(cols[j], y, F, mains[j], REG_MAIN, SHRINK)
        step(cols[d], y, F, bias, REG_MAIN, SHRINK)

    p = 1.0 / (1.0 + np.exp(-F))
    g = p - y
    h = p * (1.0 - p) + 1e-6
    cand = []
    for a in range(d):
        ca = X[:, a] >> SHIFT
        for b in range(a + 1, d):
            idx = (ca << SHIFT) | (X[:, b] >> SHIFT)
            G = np.bincount(idx, weights=g, minlength=256)[:256]
            H = np.bincount(idx, weights=h, minlength=256)[:256]
            cand.append((float(np.sum(G * G / (H + REG_PAIR))), a, b))
    cand.sort(key=lambda t: (-t[0], t[1], t[2]))
    pairs = [(a, b, np.zeros(256)) for _, a, b in cand[:N_PAIRS]]
    pcols = [((X[:, a].astype(np.intp) >> SHIFT) << SHIFT) | (X[:, b] >> SHIFT) for a, b, _ in pairs]

    for _ in range(EPOCHS):
        for j in range(d):
            step(cols[j], y, F, mains[j], REG_MAIN, SHRINK)
        step(cols[d], y, F, bias, REG_MAIN, SHRINK)
        for pc, (_, _, t) in zip(pcols, pairs):
            step(pc, y, F, t, REG_PAIR, SHRINK)

    out = struct.pack("<4i", MAGIC, d, len(pairs), SHIFT)
    out += np.stack(mains).astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    for a, b, t in pairs:
        out += struct.pack("<2i", a, b) + t.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-ebm: additive + pairwise table scorer. ./infer weights.bin in.rec N
 * Score = bias + sum_j mains[j][x[j]] + sum_pairs table[((x[j1]>>s)<<4)|(x[j2]>>s)];
 * output byte = score > 0 ? 1 : 0. Format: see train.py. */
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
    int32_t magic, d, np_, s;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&np_, wb + 8, 4); memcpy(&s, wb + 12, 4);
    if (magic != 0x45424D31 || d < 1 || d > 256 || np_ < 0 || np_ > 4096 || s < 0 || s > 7) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    long expect = 16 + 4L * d * 256 + 4L + (long)np_ * (8 + 4L * 256);
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mains = (const float *)(wb + 16);
    const float *bias = mains + (long)d * 256;
    const unsigned char *pp = (const unsigned char *)(bias + 1);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char ob[1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float acc = *bias;
        for (int j = 0; j < d; j++) acc += mains[(long)j * 256 + xi[j]];
        const unsigned char *q = pp;
        for (int t = 0; t < np_; t++) {
            int j1 = q[0] | q[1] << 8, j2 = q[2] | q[3] << 8;
            const float *tab = (const float *)(q + 8);
            if (j1 >= d || j2 >= d) { fprintf(stderr, "bad pair\n"); return 3; }
            unsigned b1 = xi[j1] >> s, b2 = xi[j2] >> s;
            acc += tab[(b1 << 4) | b2];
            q += 8 + 4L * 256;
        }
        ob[0] = acc > 0.0f ? 1 : 0;
        put_rec(stdout, ob, 1);
    }
    return 0;
}
```