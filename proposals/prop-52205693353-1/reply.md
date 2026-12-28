```hypothesis
Family: label-ebm — a cyclic gradient-boosted additive model ("Explainable Boosting Machine" style) over the card's 256-level bins, plus a small set of pruned pairwise interaction terms on 32-bucket coarsened features. Each feature contributes a 256-entry log-odds lookup table; the top-16 feature pairs (chosen by residual chi-square-style gain after main effects) contribute 32x32 tables built from a per-feature 256->32 remap (ordinal: value>>3; categorical: top-31 categories, rest merged). Training is deterministic histogram refitting (bincount of gradients, smoothed -S/(cnt+lam), clipped, shrunk), no RNG.
Why it should do well: Adult's signal is largely additive in quantile bins plus a few strong interactions (age×education, hours×occupation...), exactly EBM's shape; dev accuracy should land near/above label-gbdt (0.8664) while inference is ~46 table lookups in ~280 KB of tables, far below 7570 Ir/item.
Falsification: if dev accuracy stays below ~0.860, interactions on 32 buckets are too coarse / cyclic refitting overfits, and the family loses to gbdt on both axes.
```

```python
"""label-ebm: cyclic boosted additive model + pruned pairwise interactions for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seedless, single thread)
Weights: int32 magic 0x45424D31, d, K, PB; K pair ints (2K int32); uint8 R[d][256] (256->PB remap);
float32 T1[d][256] main-effect log-odds tables; float32 P2[K][PB*PB] interaction tables."""
import json, math, struct, sys

import numpy as np

ETA_F, LAM_F, CAP_F = 0.5, 30.0, 4.0
ETA_P, LAM_P, CAP_P = 0.3, 100.0, 3.0
PASSES, K_PAIRS, PBINS = 8, 16, 32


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
    types = card["input"]["types"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.int32)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = len(y)

    # per-feature 256 -> PBINS remaps (used only for pairwise tables)
    R = np.zeros((d, 256), np.uint8)
    for j, t in enumerate(types):
        if t == "categorical":
            cnt = np.bincount(X[:, j], minlength=256)
            order = sorted(range(256), key=lambda v: (-int(cnt[v]), v))
            m = np.full(256, PBINS - 1, np.uint8)
            r = 0
            for v in order:
                if cnt[v] == 0 or r >= PBINS - 1:
                    break
                m[v] = r
                r += 1
            R[j] = m
        else:
            R[j] = (np.arange(256) // (256 // PBINS)).astype(np.uint8)
    XR = np.stack([R[j][X[:, j]] for j in range(d)], axis=1).astype(np.int64)

    p0 = min(max(y.mean(), 1e-6), 1 - 1e-6)
    F = np.full(n, math.log(p0 / (1 - p0)))
    T1 = np.zeros((d, 256))
    cntX = [np.bincount(X[:, j], minlength=256).astype(np.float64) for j in range(d)]

    def sig():
        return 1.0 / (1.0 + np.exp(-F))

    # one pass of main effects first (also used for pair selection)
    p = sig()
    for j in range(d):
        g = p - y
        S = np.bincount(X[:, j], weights=g, minlength=256)
        upd = np.clip(-S / (cntX[j] + LAM_F), -CAP_F, CAP_F) * ETA_F
        T1[j] += upd
        F[:] += upd[X[:, j]]
        p = sig()

    # pair selection by smoothed gain on residuals
    g = p - y
    keys, scores = {}, []
    for a in range(d):
        for b in range(a + 1, d):
            key = XR[:, a] * PBINS + XR[:, b]
            cnt = np.bincount(key, minlength=PBINS * PBINS).astype(np.float64)
            S = np.bincount(key, weights=g, minlength=PBINS * PBINS)
            scores.append((float(np.sum(S * S / (cnt + LAM_P))), a, b))
            keys[(a, b)] = key
    scores.sort(reverse=True)
    pairs = [(a, b) for _, a, b in scores[:K_PAIRS]]

    P2 = np.zeros((len(pairs), PBINS, PBINS))
    cntP = []
    for a, b in pairs:
        cntP.append(np.bincount(keys[(a, b)], minlength=PBINS * PBINS).astype(np.float64))

    # cyclic boosting: main effects then interactions, residuals refreshed after each update
    for _ in range(PASSES):
        for j in range(d):
            p = sig()
            g = p - y
            S = np.bincount(X[:, j], weights=g, minlength=256)
            upd = np.clip(-S / (cntX[j] + LAM_F), -CAP_F, CAP_F) * ETA_F
            T1[j] += upd
            F[:] += upd[X[:, j]]
        for k, (a, b) in enumerate(pairs):
            p = sig()
            g = p - y
            key = keys[(a, b)]
            S = np.bincount(key, weights=g, minlength=PBINS * PBINS)
            upd = np.clip(-S / (cntP[k] + LAM_P), -CAP_P, CAP_P) * ETA_P
            P2[k] += upd.reshape(PBINS, PBINS)
            F[:] += upd[key]

    out = struct.pack("<4i", 0x45424D31, d, len(pairs), PBINS)
    for a, b in pairs:
        out += struct.pack("<2i", a, b)
    out += R.tobytes()
    out += T1.astype("<f4").tobytes()
    out += P2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-ebm inference: ./infer weights.bin in.rec N
 * Score = sum_j T1[j][x[j]] + sum_k P2[k][R[a][x[a]]*PB + R[b][x[b]]]; class 1 iff score > 0.
 * Format: see train.py. Validates the weights file size exactly. */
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
    unsigned char *w = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = w[0] | w[1] << 8 | w[2] << 16 | (int32_t)w[3] << 24;
    int d = w[4] | w[5] << 8 | w[6] << 16 | (int32_t)w[7] << 24;
    int K = w[8] | w[9] << 8 | w[10] << 16 | (int32_t)w[11] << 24;
    int PB = w[12] | w[13] << 8 | w[14] << 16 | (int32_t)w[15] << 24;
    if (magic != 0x45424D31 || d < 1 || d > 4096 || K < 0 || K > 65536 || PB < 1 || PB > 256) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long want = 16L + 8L * K + (long)d * 256 + 4L * ((long)d * 256 + (long)K * PB * PB);
    if (nw != want) { fprintf(stderr, "bad weights size\n"); return 3; }
    const int32_t *pairs = (const int32_t *)(w + 16);
    const unsigned char *R = w + 16 + 8L * K;
    const float *T1 = (const float *)(R + (long)d * 256);
    const float *P2 = T1 + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double acc = 0.0;
        for (int j = 0; j < d; j++) acc += T1[(long)j * 256 + xi[j]];
        for (int t = 0; t < K; t++) {
            int a = pairs[2 * t], b = pairs[2 * t + 1];
            if (a < 0 || a >= d || b < 0 || b >= d) { fprintf(stderr, "bad pair\n"); return 3; }
            int ra = R[(long)a * 256 + xi[a]], rb = R[(long)b * 256 + xi[b]];
            acc += P2[((long)t * PB + ra) * PB + rb];
        }
        unsigned char best = acc > 0.0 ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```