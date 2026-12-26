```hypothesis
Family: label-resid-logit — a "structured residual" model, unlike the existing per-byte-table families.
Idea: anomaly windows here are normal noisy sinusoids with an injected spike, level shift, or frequency
change. The model learns a per-position Gaussian baseline (mean/sd over normal training windows), then
featurizes each window by its z-scored residual shape: max|z|, mean|z|, tail fraction, max/std of the
residual first difference, residual mean (level shift), first-half vs second-half mean (level shift),
and lag-1 residual autocorrelation (frequency change). A small L2 logistic regression over these 8
features (with a class-weight for the 10% imbalance) should separate the three injection types far
better than a linear model on raw bytes, since anomalies are localized shape departures, not byte-value
patterns. Cost per item is a few dozen flops, far below label-linear's 64x256 table lookups.
Result that would show it fails: dev accuracy at or below label-linear / majority (~0.895), meaning the
residual statistics do not capture the injections; then the per-byte table model should be preferred.
```

```python
"""label-resid-logit: per-position baseline + residual-shape features + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Weights: int32 magic 0x315A5243 ('CRZ1'), d, F, C; float32 mu[d], sd[d], fmu[F], finv[F], w[F], b.
infer computes z-scored residuals vs the learned per-position baseline, 8 shape features,
standardizes them, and class 1 iff w.fstd + b > 0. Decision bias b is tuned on the card's
tuning split (last 20% of train.in, file order) only."""
import json, struct, sys

import numpy as np

SEED = 1
F = 8
STEPS, LR, L2 = 4000, 0.05, 1e-3
MAGIC = 0x315A5243


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(xv, mu, sd):
    r = (xv - mu) / sd
    a = np.abs(r)
    dr = np.diff(r, axis=1)
    return np.stack([
        a.max(axis=1),
        a.mean(axis=1),
        (a > 3.0).mean(axis=1),
        np.abs(dr).max(axis=1),
        dr.std(axis=1),
        r.mean(axis=1),
        r[:, :32].mean(axis=1) - r[:, 32:].mean(axis=1),
        (r[:, :-1] * r[:, 1:]).sum(axis=1) / ((r * r).sum(axis=1) + 1e-9),
    ], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    recs = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d)
    xv = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = len(y)
    nrm = y == 0
    mu = xv[nrm].mean(axis=0)
    sd = xv[nrm].std(axis=0)
    sd = np.sqrt(sd * sd + 1e-4)
    Ftr = features(xv, mu, sd)
    fm = Ftr.mean(axis=0)
    fs = Ftr.std(axis=0)
    fs = np.where(fs > 1e-9, fs, 1.0)
    Z = (Ftr - fm) / fs
    # class weights for imbalance
    n1 = max(int((y == 1).sum()), 1)
    w1 = min((n - n1) / float(n1), 10.0)
    cw = np.where(y == 1, w1, 1.0)
    cw /= cw.mean()
    yy = y.astype(np.float64)
    w = np.zeros(F)
    b = 0.0
    m = np.zeros(F); v = np.zeros(F); mb = 0.0; vb = 0.0
    for t in range(1, STEPS + 1):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = p - yy
        gw = (Z * cw[:, None]).T @ g / n + L2 * w
        gb = float((cw * g).mean())
        m = 0.9 * m + 0.1 * gw; v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    # tune decision bias on the tuning split only (last 20% of train.in, file order)
    ntr = (n * 4) // 5
    stub = Z[ntr:] @ w
    yl = y[ntr:]
    order = np.argsort(stub, kind="stable")
    sv, sy = stub[order], yl[order]
    best_b, best_acc = 0.0, -1.0
    cands = [-(sv[0]) - 1e-6]
    cands += [-(sv[i] + sv[i + 1]) / 2.0 for i in range(len(sv) - 1)]
    cands += [-(sv[-1]) + 1e-6]
    # evaluate on a coarse then fine grid over score range for speed and stability
    lo, hi = stub.min() - 1.0, stub.max() + 1.0
    grid = np.linspace(lo, hi, 2001)
    for b0 in grid:
        pred = (stub + b0) > 0
        acc = float((pred == yl).mean())
        if acc > best_acc:
            best_acc, best_b = acc, float(b0)
    b = b + best_b
    out = struct.pack("<4i", MAGIC, d, F, card["classes"])
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += fm.astype("<f4").tobytes() + fs.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid-logit: ./infer weights.bin in.rec N
 * Recomputes the residual-shape features and applies the stored logistic model.
 * Weights: int32 magic 0x315A5243, d, F, C; float32 mu[d], sd[d], fmu[F], finv[F], w[F], b.
 * Output: one byte per record: 1 iff score > 0. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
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

static float rd_f(const unsigned char *p) {
    union { uint32_t u; float f; } c;
    c.u = p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24;
    return c.f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = (int32_t)((uint32_t)wb[0] | (uint32_t)wb[1] << 8 | (uint32_t)wb[2] << 16 | (uint32_t)wb[3] << 24);
    int d, F, C;
    memcpy(&magic, wb, 4); /* keep magic read via memcpy-free path above */
    int32_t hd[3];
    memcpy(hd, wb + 4, 12);
    magic = (int32_t)((uint32_t)wb[0] | (uint32_t)wb[1] << 8 | (uint32_t)wb[2] << 16 | (uint32_t)wb[3] << 24);
    d = hd[0]; F = hd[1]; C = hd[2];
    if (magic != 0x315A5243 || d < 2 || F != 8 || C != 2 ||
        nw != 16 + 4L * (2L * d + 3L * F + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const unsigned char *p = wb + 16;
    const unsigned char *mu_b = p; p += 4L * d;
    const unsigned char *sd_b = p; p += 4L * d;
    const unsigned char *fm_b = p; p += 4L * F;
    const unsigned char *fs_b = p; p += 4L * F;
    const unsigned char *w_b  = p; p += 4L * F;
    float bias = rd_f(p);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *r = malloc(sizeof(double) * (size_t)d);
    unsigned char out[1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double sum2 = 0.0;
        for (int j = 0; j < d; j++) {
            double mu = rd_f(mu_b + 4L * j), sd = rd_f(sd_b + 4L * j);
            if (sd <= 0.0) sd = 1.0;
            double xv = (double)xi[j] * (8.0 / 255.0) - 4.0;
            r[j] = (xv - mu) / sd;
            sum2 += r[j] * r[j];
        }
        double amax = 0.0, amean = 0.0, frac = 0.0;
        double dmax = 0.0, dsum = 0.0, dsum2 = 0.0;
        double rsum = 0.0, h1 = 0.0, h2 = 0.0, cross = 0.0;
        for (int j = 0; j < d; j++) {
            double a = r[j] > 0 ? r[j] : -r[j];
            if (a > amax) amax = a;
            amean += a;
            if (a > 3.0) frac += 1.0;
            rsum += r[j];
            if (j < d / 2) h1 += r[j]; else h2 += r[j];
            if (j + 1 < d) {
                double dd = r[j + 1] - r[j], ad = dd > 0 ? dd : -dd;
                if (ad > dmax) dmax = ad;
                dsum += dd; dsum2 += dd * dd;
                cross += r[j] * r[j + 1];
            }
        }
        double fm[8], fs[8], w[8];
        for (int j = 0; j < F; j++) { fm[j] = rd_f(fm_b + 4L * j); fs[j] = rd_f(fs_b + 4L * j); w[j] = rd_f(w_b + 4L * j); }
        double f[8];
        int half = d / 2;
        f[0] = amax;
        f[1] = amean / d;
        f[2] = frac / d;
        f[3] = dmax;
        f[4] = (d - 1) > 0 ? dsum2 / (d - 1) : 0.0;
        { double m = dsum / (d > 1 ? d - 1 : 1); f[4] -= m * m; if (f[4] < 0) f[4] = 0; f[4] = sqrt(f[4]); }
        f[5] = rsum / d;
        f[6] = h1 / half - h2 / (d - half);
        f[7] = cross / (sum2 + 1e-9);
        double s = bias;
        for (int j = 0; j < F; j++) {
            double z = fs[j] > 1e-9 ? (f[j] - fm[j]) / fs[j] : 0.0;
            s += w[j] * z;
        }
        out[0] = s > 0.0 ? 1 : 0;
        put_rec(stdout, out, 1);
    }
    return 0;
}
```