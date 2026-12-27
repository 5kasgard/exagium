```hypothesis
Family: label-sinfeat — an analytic feature extractor plus binary logistic regression, a new family (not in the list). Each 64-byte window is decoded to floats; features target the three injected anomaly types directly: (1) spike → max |z-score| and max |v − 3-point median|; (2) level shift → CUSUM-style split statistic (max over split points of |mean-before − mean-after| · sqrt(s(d−s)/d)) and its location; (3) frequency change → residual of a least-squares single-sinusoid fit at the dominant DFT frequency (rms and max), residual ratio when fitting each half with its own dominant frequency, and half-vs-half zero-crossing-rate difference; plus first-difference statistics. A deterministic full-batch Adam logistic head is trained on these ~10 features. The anomaly types are low-dimensional and exactly match these statistics, so this should beat the byte-table linear model, which must learn them implicitly. Failure mode: if dev accuracy of the feature model is below label-linear (or equal but not cheaper), the analytic features are missing something the learned table captured.
```

```python
"""label-sinfeat: analytic anomaly features + logistic regression for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features per window (decoded v = x*8/255 - 4): max|z|, max|v-med3|/sd, max CUSUM split stat /sd,
split argmax position/d, rms+max residual of best single-sinusoid fit /sd, half-fit residual ratio,
half zero-crossing-rate difference, std/max of first differences /sd.
Weights: int32 magic 0x314E4953, int32 F; float32 fmu[F], fsd[F], w[F], b. Predict 1 iff w.z+b > 0.
No hyperparameter search is performed (fixed settings), so no tuning split is consulted."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, ITERS = 1, 0.03, 1e-3, 3000
MAGIC = 0x314E4953


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def best_fit(V, dd, kmax):
    """Per row of V (n,dd): pick dominant frequency k in 1..kmax by E=rc^2/cc+rs^2/ss (first max wins),
    least-squares fit a*cos+b*sin at that k; return rms and max|residual| per row."""
    n, d = V.shape
    t = np.arange(d)
    R = V - V.mean(1, keepdims=True)
    E = np.empty((n, kmax))
    A = np.empty((kmax, n))
    B = np.empty((kmax, n))
    for i, k in enumerate(range(1, kmax + 1)):
        c = np.cos(2 * np.pi * k * t / d)
        s = np.sin(2 * np.pi * k * t / d)
        cc, ss = (c * c).sum(), (s * s).sum()
        rc, rs = R @ c, R @ s
        E[:, i] = rc * rc / cc + rs * rs / ss
        A[i] = rc / cc
        B[i] = rs / ss
    kb = E.argmax(1)
    rows = np.arange(n)
    res = R - A[kb, rows][:, None] * np.cos(2 * np.pi * (kb + 1) * t / d)[None, :] \
             - B[kb, rows][:, None] * np.sin(2 * np.pi * (kb + 1) * t / d)[None, :]
    return np.sqrt((res * res).mean(1)), np.abs(res).max(1)


def features(V):
    n, d = V.shape
    m = V.mean(1, keepdims=True)
    sd = V.std(1, keepdims=True)
    sd = np.where(sd < 1e-9, 1.0, sd)
    zs = (V - m) / sd
    f0 = np.abs(zs).max(1)
    P = np.pad(V, ((0, 0), (1, 1)), mode="edge")
    med3 = np.median(np.stack([P[:, i:i + d] for i in range(3)]), axis=0)
    f1 = np.abs(V - med3).max(1) / sd[:, 0]
    cs = np.cumsum(V, axis=1)
    s = np.arange(1, d)
    A = cs[:, :-1] / s
    B = (cs[:, -1:] - cs[:, :-1]) / (d - s)
    stat = np.abs(A - B) * np.sqrt(s * (d - s) / d)
    kb = stat.argmax(1)
    f2 = stat.max(1) / sd[:, 0]
    f3 = (kb + 1) / d
    rw, mw = best_fit(V, d, d // 2 - 1)
    r1, _ = best_fit(V[:, :d // 2], d // 2, d // 4 - 1)
    r2, _ = best_fit(V[:, d // 2:], d // 2, d // 4 - 1)
    rh = np.sqrt((r1 * r1 + r2 * r2) / 2)
    f4, f5, f6 = rw / sd[:, 0], mw / sd[:, 0], rh / (rw + 1e-12)
    def zc(H):
        Hc = H - H.mean(1, keepdims=True)
        return (Hc[:, :-1] * Hc[:, 1:] < 0).sum(1)
    f7 = np.abs(zc(V[:, :d // 2]) - zc(V[:, d // 2:])) / (d / 2)
    dif = np.diff(V, axis=1)
    f8 = dif.std(1) / sd[:, 0]
    f9 = np.abs(dif).max(1) / sd[:, 0]
    return np.stack([f0, f1, f2, f3, f4, f5, f6, f7, f8, f9], axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    F = features(V)
    fmu, fsd = F.mean(0), F.std(0)
    fsd = np.where(fsd < 1e-9, 1.0, fsd)
    Z = (F - fmu) / fsd
    n = len(Z)
    w = np.zeros(Z.shape[1])
    b = 0.0
    mw = np.zeros_like(w)
    vw = np.zeros_like(w)
    mb = vb = 0.0
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = p - y
        gw = Z.T @ g / n + L2 * w
        gb = g.mean()
        mw = 0.9 * mw + 0.1 * gw
        vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    nf = Z.shape[1]
    out = struct.pack("<2i", MAGIC, nf)
    out += np.concatenate([fmu, fsd, w, [b]]).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sinfeat: ./infer weights.bin in.rec N
 * Recomputes the analytic features of train.py per 64-byte window and applies a linear
 * logistic head. Weights: int32 magic 0x314E4953, int32 F; float32 fmu[F], fsd[F], w[F], b.
 * Output: one byte per record, 1 iff w.z + b > 0. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define HALF 32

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

/* best single-sinusoid fit residual: rms and max|res| (mirrors best_fit in train.py) */
static void fit_res(const double *v, int d, int kmax, double *rms, double *mx) {
    double mean = 0.0;
    for (int i = 0; i < d; i++) mean += v[i];
    mean /= d;
    double R[D];
    for (int i = 0; i < d; i++) R[i] = v[i] - mean;
    double bestE = -1.0; int bk = 1; double ba = 0.0, bb = 0.0;
    for (int k = 1; k <= kmax; k++) {
        double cc = 0, ss = 0, rc = 0, rs = 0;
        for (int i = 0; i < d; i++) {
            double c = cos(2.0 * M_PI * k * i / d), s = sin(2.0 * M_PI * k * i / d);
            cc += c * c; ss += s * s; rc += R[i] * c; rs += R[i] * s;
        }
        double E = rc * rc / cc + rs * rs / ss;
        if (E > bestE) { bestE = E; bk = k; ba = rc / cc; bb = rs / ss; }
    }
    double sum = 0.0, m = 0.0;
    for (int i = 0; i < d; i++) {
        double r = R[i] - ba * cos(2.0 * M_PI * bk * i / d) - bb * sin(2.0 * M_PI * bk * i / d);
        sum += r * r;
        if (fabs(r) > m) m = fabs(r);
    }
    *rms = sqrt(sum / d);
    *mx = m;
}

static double med3(double a, double b, double c) {
    if (a > b) { double t = a; a = b; b = t; }
    if (b > c) { double t = b; b = c; c = t; }
    if (a > b) { double t = a; a = b; b = t; }
    return b;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 8 || hd[0] != 0x314E4953) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1];
    if (F < 1 || F > 1024 || nw != 8 + 4L * (3L * F + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *fmu = (const float *)(hd + 2), *fsd = fmu + F, *w = fsd + F;
    float b = w[F];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[D], dif[D - 1];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double mean = 0.0;
        for (int j = 0; j < D; j++) { v[j] = xi[j] * (8.0 / 255.0) - 4.0; mean += v[j]; }
        mean /= D;
        double var = 0.0;
        for (int j = 0; j < D; j++) { double z = v[j] - mean; var += z * z; }
        var /= D;
        double sd = sqrt(var); if (sd < 1e-9) sd = 1e-9;
        double f[16]; int nf = 0;
        /* f0: max |z| */
        double m0 = 0.0;
        for (int j = 0; j < D; j++) { double a = fabs(v[j] - mean) / sd; if (a > m0) m0 = a; }
        f[nf++] = m0;
        /* f1: max |v - median3| / sd */
        double m1 = 0.0;
        for (int j = 0; j < D; j++) {
            int lo = j > 0 ? j - 1 : 0, hi = j < D - 1 ? j + 1 : D - 1;
            double a = fabs(v[j] - med3(v[lo], v[j], v[hi])) / sd;
            if (a > m1) m1 = a;
        }
        f[nf++] = m1;
        /* f2, f3: CUSUM split statistic and location */
        double cs[D]; cs[0] = v[0];
        for (int j = 1; j < D; j++) cs[j] = cs[j - 1] + v[j];
        double tot = cs[D - 1], best = -1.0; int bs = 1;
        for (int s = 1; s < D; s++) {
            double A = cs[s - 1] / s, B = (tot - cs[s - 1]) / (D - s);
            double st = fabs(A - B) * sqrt((double)s * (D - s) / D);
            if (st > best) { best = st; bs = s; }
        }
        f[nf++] = best / sd;
        f[nf++] = (double)bs / D;
        /* f4, f5: whole-window fit residuals */
        double rw, mw, r1, m1h, r2, m2h;
        fit_res(v, D, D / 2 - 1, &rw, &mw);
        f[nf++] = rw / sd;
        f[nf++] = mw / sd;
        /* f6: half-fit residual ratio */
        fit_res(v, HALF, HALF / 2 - 1, &r1, &m1h);
        fit_res(v + HALF, HALF, HALF / 2 - 1, &r2, &m2h);
        double rh = sqrt((r1 * r1 + r2 * r2) / 2.0);
        f[nf++] = rh / (rw + 1e-12);
        /* f7: zero-crossing-rate half difference */
        int z1 = 0, z2 = 0;
        for (int j = 0; j < HALF - 1; j++) {
            if ((v[j] - mean) * (v[j + 1] - mean) < 0) z1++;
            if ((v[HALF + j] - mean) * (v[HALF + j + 1] - mean) < 0) z2++;
        }
        f[nf++] = fabs((double)(z1 - z2)) / (D / 2.0);
        /* f8, f9: first-difference stats */
        double dmean = 0.0, dvar = 0.0, dm = 0.0;
        for (int j = 0; j < D - 1; j++) {
            dif[j] = v[j + 1] - v[j];
            dmean += dif[j];
            if (fabs(dif[j]) > dm) dm = fabs(dif[j]);
        }
        dmean /= (D - 1);
        for (int j = 0; j < D - 1; dvar += (dif[j] - dmean) * (dif[j] - dmean), j++);
        dvar /= (D - 1);
        f[nf++] = sqrt(dvar) / sd;
        f[nf++] = dm / sd;
        if (nf != F) { fprintf(stderr, "feature count mismatch\n"); return 3; }
        double score = b;
        for (int j = 0; j < F; j++) {
            double z = (f[j] - fmu[j]) / (fsd[j] == 0.0f ? 1.0f : fsd[j]);
            score += w[j] * z;
        }
        unsigned char out = score > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```