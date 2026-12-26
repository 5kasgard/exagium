```hypothesis
Family: label-resid — hand-crafted "shape residual" features + deterministic weighted logistic regression (Newton IRLS).
Rationale: the three injected anomaly types (spike, level shift, frequency change) are defined by local signal structure,
not by global byte statistics, so a raw linear model on byte tables (label-linear) must learn them indirectly. I compute,
per window: max/mean-top-3 first differences (spike), sliding mean-contrast at widths 4 and 8 (level shift), stats of the
residual against a width-5 box smoother (spike + shift), half-window zero-crossing counts and second-difference energy
ratio (frequency change), and half-mean contrast. A 12-feature logistic model should isolate these mechanisms at ~1/50
the training cost and much lower inference cost than any table/MLP family, and tune its decision threshold on the tuning
split. Falsifier: if dev accuracy of label-resid is below label-linear (or equal with no cost win), the features do not
capture the injected anomaly types and the family fails.
```

```python
"""Residual-shape feature family for fixed-size ordinal byte windows (anomaly task).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, stdlib+numpy, single thread)
Features per window: jump-spike stats, sliding level-shift contrasts (w=4,8), smoothed-residual stats,
half-window zero-crossing counts and second-difference energy ratio, half-mean contrast.
Weighted logistic regression via Newton IRLS (fixed iterations, deterministic); positive-class weight and
decision threshold chosen on the tuning split (last 20% of train.in, file order), then refit on all of train.
weights.bin: int32 magic 0x31534641, int32 d, int32 F, then F+1 float64 (w[0..F-1], bias-with-threshold)."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x31534641


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    n, d = X.shape
    Xd = X.astype(np.float64)
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(Xd, axis=1)], axis=1)
    F = []
    diff = np.abs(np.diff(Xd, axis=1))
    F.append(diff.max(axis=1))
    F.append(np.sort(diff, axis=1)[:, -3:].mean(axis=1))
    for w in (4, 8):
        best = np.zeros(n)
        for i in range(w, d - w + 1):
            a = (cs[:, i] - cs[:, i - w]) / w
            b = (cs[:, i + w] - cs[:, i]) / w
            best = np.maximum(best, np.abs(b - a))
        F.append(best)
    sm = np.empty_like(Xd)
    for i in range(d):
        lo, hi = max(0, i - 2), min(d, i + 3)
        sm[:, i] = (cs[:, hi] - cs[:, lo]) / (hi - lo)
    r = Xd - sm
    ar = np.abs(r)
    F.append(ar.max(axis=1))
    F.append(np.sort(ar, axis=1)[:, -5:].mean(axis=1))
    F.append(r.std(axis=1))
    sgn = r > 0
    zc = (sgn[:, 1:] != sgn[:, :-1]).astype(np.float64)
    z1 = zc[:, :d // 2].sum(axis=1)
    z2 = zc[:, d // 2:].sum(axis=1)
    F.append(z1)
    F.append(z2)
    F.append(np.abs(z1 - z2))
    d2 = Xd[:, 2:] - 2.0 * Xd[:, 1:-1] + Xd[:, :-2]
    h = d2.shape[1] // 2
    F.append(np.log1p((d2[:, h:] ** 2).sum(axis=1)) - np.log1p((d2[:, :h] ** 2).sum(axis=1)))
    F.append(Xd[:, :d // 2].mean(axis=1) - Xd[:, d // 2:].mean(axis=1))
    return np.column_stack(F)


def fit_newton(S, y, pw, iters=25, ridge=1e-3):
    n, F = S.shape
    Sw = np.concatenate([S, np.ones((n, 1))], axis=1)
    w = np.zeros(F + 1)
    cw = np.where(y == 1, pw, 1.0)
    eye = np.eye(F + 1)
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(Sw @ w)))
        p = np.clip(p, 1e-9, 1 - 1e-9)
        g = Sw.T @ ((p - y) * cw) / n + ridge * w
        Hs = Sw.T @ (Sw * (p * (1 - p) * cw)[:, None]) / n + ridge * eye
        step = np.linalg.solve(Hs, g)
        w = w - step
        if np.max(np.abs(step)) < 1e-10:
            break
    return w


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    A = feats(X)
    F = A.shape[1]
    ntr = n * 4 // 5  # tuning split: last 20%, file order
    mu, sd = A[:ntr].mean(axis=0), A[:ntr].std(axis=0)
    sd = np.where(sd == 0, 1.0, sd)
    S = (A - mu) / sd
    pos = int((y[:ntr] == 1).sum())
    neg = ntr - pos
    pw = neg / max(pos, 1)
    w = fit_newton(S[:ntr], y[:ntr], pw)
    # tune decision threshold on the tuning split (rule: score > t -> class 1, strict)
    scv = S[ntr:] @ w
    yv = y[ntr:]
    cands = np.unique(np.concatenate([scv, [scv.min() - 1.0, scv.max() + 1.0]]))
    best_t, best_acc = None, -1.0
    for t in cands:
        acc = float(((scv > t).astype(np.int64) == yv).mean())
        if acc > best_acc:
            best_acc, best_t = acc, float(t)
    # refit on all of train with the same standardisation and class weight
    posA = int((y == 1).sum())
    pwA = (n - posA) / max(posA, 1)
    w = fit_newton(S, y, pwA)
    wc = w[:F] / sd
    bias = w[F] - float((w[:F] * mu / sd).sum()) - best_t
    out = struct.pack("<3i", MAGIC, d, F) + np.concatenate([wc, [bias]]).astype("<d").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Residual-shape feature family for anomaly windows: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte: 1 if score > 0 else 0.
 * Weights format (see train.py): int32 magic 0x31534641, int32 d, int32 F, then F+1 float64 (w, b). */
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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double mean_topk(double *v, int n, int k) { /* k largest, average; deterministic */
    qsort(v, (size_t)n, sizeof(double), cmpd);
    double s = 0.0;
    for (int i = n - k; i < n; i++) s += v[i];
    return s / k;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || memcmp(wb, "\x41\x46\x53\x31", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, F;
    memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4);
    if (d < 16 || d % 2 != 0 || F < 1 || d > 65536 ||
        nw != 12 + 8L * ((long)F + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *w = (const double *)(wb + 12);
    const double bias = w[F];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *xv = malloc(sizeof(double) * d);
    double *cs = malloc(sizeof(double) * (d + 1));
    double *sm = malloc(sizeof(double) * d);
    double *r = malloc(sizeof(double) * d);
    double *tmp = malloc(sizeof(double) * (d > 64 ? d : 64));
    int h = d / 2, h2 = (d - 2) / 2;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xv[j] = (double)xi[j];
        cs[0] = 0.0;
        for (int j = 0; j < d; j++) cs[j + 1] = cs[j] + xv[j];
        double f[12]; int fi = 0;
        /* 0: max |diff| ; 1: mean top-3 |diff| */
        for (int j = 0; j < d - 1; j++) tmp[j] = fabs(xv[j + 1] - xv[j]);
        double mx = tmp[0]; for (int j = 1; j < d - 1; j++) if (tmp[j] > mx) mx = tmp[j];
        f[fi++] = mx;
        f[fi++] = mean_topk(tmp, d - 1, 3);
        /* 2,3: level shift contrast, widths 4 and 8 */
        for (int wi = 0; wi < 2; wi++) {
            int w2 = wi == 0 ? 4 : 8;
            double best = 0.0;
            for (int s = w2; s + w2 <= d; s++) {
                double a = (cs[s] - cs[s - w2]) / w2;
                double b = (cs[s + w2] - cs[s]) / w2;
                double v = fabs(b - a);
                if (v > best) best = v;
            }
            f[fi++] = best;
        }
        /* 4,5,6: smoothed residual stats */
        for (int j = 0; j < d; j++) {
            int lo = j - 2 < 0 ? 0 : j - 2, hi = j + 3 > d ? d : j + 3;
            sm[j] = (cs[hi] - cs[lo]) / (hi - lo);
        }
        double armx = 0.0, s1 = 0.0, s2 = 0.0;
        for (int j = 0; j < d; j++) {
            r[j] = xv[j] - sm[j];
            double a = fabs(r[j]);
            if (a > armx) armx = a;
            s1 += r[j]; s2 += r[j] * r[j];
        }
        f[fi++] = armx;
        for (int j = 0; j < d; j++) tmp[j] = fabs(r[j]);
        f[fi++] = mean_topk(tmp, d, 5);
        double m = s1 / d;
        f[fi++] = sqrt(s2 / d - m * m);
        /* 7,8,9: half-window zero crossings of residual */
        int z1 = 0, z2 = 0;
        for (int j = 0; j < d - 1; j++)
            if ((r[j] > 0) != (r[j + 1] > 0)) { if (j < h) z1++; else z2++; }
        f[fi++] = (double)z1;
        f[fi++] = (double)z2;
        f[fi++] = (double)(z1 > z2 ? z1 - z2 : z2 - z1);
        /* 10: log second-difference energy ratio (halves) */
        double e1 = 0.0, e2 = 0.0;
        for (int j = 0; j < d - 2; j++) {
            double v = xv[j + 2] - 2.0 * xv[j + 1] + xv[j];
            if (j < h2) e1 += v * v; else e2 += v * v;
        }
        f[fi++] = log1p(e2) - log1p(e1);
        /* 11: half-mean contrast */
        double m1 = 0.0, m2 = 0.0;
        for (int j = 0; j < h; j++) m1 += xv[j];
        for (int j = h; j < d; j++) m2 += xv[j];
        f[fi++] = m1 / h - m2 / (d - h);
        double s = bias;
        for (int j = 0; j < F; j++) s += w[j] * f[j];
        unsigned char out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```