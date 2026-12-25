```hypothesis
Family: label-rf — a bagged random forest over a fixed feature bank for fixed-size ordinal byte windows.
Each window is described by its raw bytes plus 11 shape statistics (half-mean shift, max/mean deviation
from the window mean, lag-1 autocorrelation, max/mean |successive difference|, range, counts of |z|>2
and |z|>3, count of |diff|>3sd, half-window |diff| shift). These directly expose the three injected
anomaly types (spike: max deviation / |z| counts; level shift: half-mean shift; frequency change:
difference-statistic shift), so axis-aligned trees need far fewer effective parameters than the linear
table model, which must learn per-byte-position weights and cannot combine evidence across positions.
120 bagged trees (gini, mtry=sqrt(F), depth 10) reduce variance; probability averaging handles the 10%
class imbalance better than a single linear score. We expect dev accuracy above label-linear at similar
or lower per-item cost (one pass of ~75 features plus ~120 shallow tree walks). If dev accuracy does not
exceed label-linear, the shape features are not capturing the anomaly types and the family fails here.
```

```python
"""Bagged random forest (label-rf) for label tasks with fixed-size ordinal byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (seed 1, deterministic, single core)
Features: raw bytes plus 11 shape statistics (half-mean shift, max/mean deviation from the window
mean, lag-1 autocorrelation, max/mean |successive difference|, range, counts of |z|>2 and |z|>3,
count of |diff|>3sd, half-window |diff| shift) to catch spikes, level shifts and frequency changes.
NTREES bagged trees, gini splits, mtry = sqrt(F), depth MAXDEPTH, min leaf MINLEAF.  Weights:
int32 magic 0x31524642, d, F, ntrees; per tree int32 nnodes then feat int32[nn], thr f64[nn],
left int32[nn], right int32[nn], val f64[nn] (leaf P(class 1))."""
import json, math, struct, sys

import numpy as np

SEED, NTREES, MAXDEPTH, MINLEAF = 1, 120, 10, 2
MAGIC = 0x31524642


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    Xd = X.astype(np.float64)
    d = Xd.shape[1]
    h = d // 2
    m = Xd.mean(1, keepdims=True)
    sd = Xd.std(1, keepdims=True)
    sd[sd <= 0] = 1.0
    dev = np.abs(Xd - m)
    dm = Xd - m
    den = (dm * dm).sum(1)
    den[den == 0] = 1.0
    dif = np.abs(np.diff(Xd, axis=1))
    hh = dif.shape[1] // 2
    sdb = sd[:, 0]
    cols = [Xd,
            Xd[:, h:].mean(1) - Xd[:, :h].mean(1),
            dev.max(1),
            dev.mean(1),
            (dm[:, :-1] * dm[:, 1:]).sum(1) / den,
            dif.max(1),
            dif.mean(1),
            Xd.max(1) - Xd.min(1),
            (dev / sd > 2).sum(1).astype(np.float64),
            (dev / sd > 3).sum(1).astype(np.float64),
            (dif > 3 * sdb[:, None]).sum(1).astype(np.float64),
            dif[:, hh:].mean(1) - dif[:, :hh].mean(1)]
    return np.concatenate([c[:, None] if c.ndim == 1 else c for c in cols], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    Xf = feats(X)
    n, F = Xf.shape
    mtry = max(1, int(round(math.sqrt(F))))
    rng = np.random.default_rng(SEED)

    trees = []
    for _ in range(NTREES):
        feat, thr, left, right, val = [], [], [], [], []
        idx0 = rng.integers(0, n, n)

        def grow(idx, depth):
            node = len(feat)
            p = float(y[idx].mean())
            feat.append(-1); thr.append(0.0); left.append(0); right.append(0); val.append(p)
            if depth >= MAXDEPTH or len(idx) < 2 * MINLEAF or p <= 0.0 or p >= 1.0:
                return node
            Xn = Xf[idx]
            best = None
            for j in rng.choice(F, mtry, replace=False):
                v = Xn[:, j]
                o = np.argsort(v, kind="stable")
                vs = v[o]
                ys = y[idx][o]
                tot = ys.sum()
                c1 = np.cumsum(ys)[:-1].astype(np.float64)
                L = np.arange(1, len(idx), dtype=np.float64)
                ok = (vs[:-1] < vs[1:]) & (L >= MINLEAF) & (L <= len(idx) - MINLEAF)
                if not ok.any():
                    continue
                pl = c1 / L
                pr = (tot - c1) / (len(idx) - L)
                imp = (L * 2 * pl * (1 - pl) + (len(idx) - L) * 2 * pr * (1 - pr)) / len(idx)
                imp[~ok] = np.inf
                i = int(np.argmin(imp))
                if best is None or imp[i] < best[0]:
                    best = (imp[i], int(j), 0.5 * (vs[i] + vs[i + 1]))
            if best is None:
                return node
            _, j, t = best
            mask = Xn[:, j] < t
            feat[node] = j
            thr[node] = t
            left[node] = grow(idx[mask], depth + 1)
            right[node] = grow(idx[~mask], depth + 1)
            return node

        grow(idx0, 0)
        trees.append((np.array(feat, np.int32), np.array(thr, np.float64),
                      np.array(left, np.int32), np.array(right, np.int32), np.array(val, np.float64)))

    out = struct.pack("<4i", MAGIC, d, F, NTREES)
    for f_, t_, l_, r_, v_ in trees:
        out += struct.pack("<i", len(f_))
        out += f_.astype("<i4").tobytes() + t_.astype("<f8").tobytes()
        out += l_.astype("<i4").tobytes() + r_.astype("<i4").tobytes() + v_.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Bagged random forest (label-rf): ./infer weights.bin in.rec N
 * Input records are d bytes; output is one byte: 1 if the averaged leaf P(class 1) > 0.5.
 * Weights: int32 magic 0x31524642, d, F, ntrees; per tree int32 nnodes, then
 * feat int32[nn], thr f64[nn], left int32[nn], right int32[nn], val f64[nn] (-1 feat = leaf). */
#include <math.h>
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

static int32_t rdi(const unsigned char *p) { int32_t v; memcpy(&v, p, 4); return v; }
static double rdd(const unsigned char *p) { double v; memcpy(&v, p, 8); return v; }

static void features(const unsigned char *xi, int d, double *fv, int F) {
    double *b = malloc(sizeof(double) * d), *dif = malloc(sizeof(double) * (d > 0 ? d - 1 : 1));
    for (int i = 0; i < d; i++) b[i] = (double)xi[i];
    double m = 0; for (int i = 0; i < d; i++) m += b[i]; m /= d;
    double v2 = 0; for (int i = 0; i < d; i++) v2 += (b[i] - m) * (b[i] - m);
    double sd = sqrt(v2 / d); if (sd <= 0) sd = 1e-12;
    int h = d / 2;
    double mh = 0, mf = 0;
    for (int i = h; i < d; i++) mh += b[i];
    for (int i = 0; i < h; i++) mf += b[i];
    if (h > 0) { mh /= (d - h); mf /= h; }
    double maxdev = 0, meandev = 0, lag1 = 0;
    if (v2 > 0) { double num = 0; for (int i = 0; i + 1 < d; i++) num += (b[i] - m) * (b[i + 1] - m); lag1 = num / v2; }
    for (int i = 0; i < d; i++) {
        double dv = fabs(b[i] - m);
        if (dv > maxdev) maxdev = dv;
        meandev += dv;
    }
    meandev /= d;
    for (int i = 0; i + 1 < d; i++) dif[i] = fabs(b[i + 1] - b[i]);
    double difmax = 0, difmean = 0;
    for (int i = 0; i + 1 < d; i++) { if (dif[i] > difmax) difmax = dif[i]; difmean += dif[i]; }
    if (d > 1) difmean /= d - 1;
    double bmin = b[0], bmax = b[0];
    for (int i = 1; i < d; i++) { if (b[i] < bmin) bmin = b[i]; if (b[i] > bmax) bmax = b[i]; }
    int c2 = 0, c3 = 0, cd = 0;
    for (int i = 0; i < d; i++) {
        double z = fabs(b[i] - m) / sd;
        if (z > 2) c2++;
        if (z > 3) c3++;
    }
    for (int i = 0; i + 1 < d; i++) if (dif[i] > 3 * sd) cd++;
    int hh = (d - 1) / 2;
    double d1 = 0, d2 = 0;
    if (hh > 0) {
        for (int i = 0; i < hh; i++) d1 += dif[i];
        d1 /= hh;
        for (int i = hh; i + 1 < d; i++) d2 += dif[i];
        d2 /= (d - 1 - hh);
    }
    for (int i = 0; i < d; i++) fv[i] = b[i];
    if (F >= d + 11) {
        fv[d] = mh - mf; fv[d + 1] = maxdev; fv[d + 2] = meandev; fv[d + 3] = lag1;
        fv[d + 4] = difmax; fv[d + 5] = difmean; fv[d + 6] = bmax - bmin;
        fv[d + 7] = (double)c2; fv[d + 8] = (double)c3; fv[d + 9] = (double)cd;
        fv[d + 10] = d2 - d1;
    }
    free(b); free(dif);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || rdi(wb) != 0x31524642) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = rdi(wb + 4), F = rdi(wb + 8), ntrees = rdi(wb + 12);
    if (d < 1 || F < d + 11 || ntrees < 1) { fprintf(stderr, "bad weights header\n"); return 3; }
    long cur = 16;
    int32_t **tf = malloc(sizeof(int32_t *) * ntrees), **tl = malloc(sizeof(int32_t *) * ntrees);
    int32_t **tr = malloc(sizeof(int32_t *) * ntrees);
    double **tt = malloc(sizeof(double *) * ntrees), **tv = malloc(sizeof(double *) * ntrees);
    for (int t = 0; t < ntrees; t++) {
        if (cur + 4 > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        int32_t nn = rdi(wb + cur); cur += 4;
        if (nn < 1 || cur + 32L * nn > nw) { fprintf(stderr, "bad weights size\n"); return 3; }
        tf[t] = (int32_t *)(wb + cur); cur += 4L * nn;
        tt[t] = (double *)(wb + cur); cur += 8L * nn;
        tl[t] = (int32_t *)(wb + cur); cur += 4L * nn;
        tr[t] = (int32_t *)(wb + cur); cur += 4L * nn;
        tv[t] = (double *)(wb + cur); cur += 8L * nn;
    }
    if (cur != nw) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fv = malloc(sizeof(double) * F);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, d, fv, F);
        double p = 0;
        for (int t = 0; t < ntrees; t++) {
            int32_t node = 0;
            while (tf[t][node] >= 0)
                node = (fv[tf[t][node]] < tt[t][node]) ? tl[t][node] : tr[t][node];
            p += tv[t][node] / ntrees;
        }
        unsigned char out = p > 0.5 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```