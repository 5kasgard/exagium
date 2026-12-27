```hypothesis
Family: label-featanom — handcrafted anomaly features + L2 logistic regression with a tuned probability threshold.
The three injected anomaly types each leave a specific scalar trace on a 64-sample window: spikes give a huge
max |x - median| and max |first difference|; level shifts show up in the half-mean difference and residuals from a
linear fit; frequency changes make the 8-bin DFT magnitudes of the first half differ from the second half. A ~41-dim
feature vector with a linear classifier should capture all three mechanisms far better than 64 per-byte linear terms
(label-linear), while inference is only ~64 samples + two 32-point DFTs plus a 41-dot product — far below
label-linear's 64*W table lookups. Failure mode: if no single linear split of these features separates anomalies,
accuracy will sit at or below label-linear's; then this family does not help.
```

```python
"""label-featanom: handcrafted anomaly features + logistic regression with tuned threshold.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, single thread, no RNG)
Features (float64 on decoded x = b*8/255 - 4): mean, std, min, max, max|x-med|, max|d|, mean|d|, std d,
max|d2|, mean1, mean2, mean1-mean2, max|linfit resid|, mean|linfit resid|, DFT mags k=1..8 of each 32-sample
half, |M1-M2| (8), spectral centroid of each half, log energy ratio. 41 features.
Weights: int32 magic 0x41464C31, d, nfeat, C; float32 mu[nf], sd[nf], W[C][nf], b[C], threshold."""
import json, math, os, struct, sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np

MAGIC = 0x41464C31
D = 64
LR, STEPS, L2S = 0.05, 3000, (1e-4, 1e-3, 1e-2)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Xb):
    x = Xb.astype(np.float64) * 8.0 / 255.0 - 4.0
    n = x.shape[0]
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    med = np.median(x, axis=1)
    t = np.arange(D, dtype=np.float64)
    tm = t.mean()
    tvar = ((t - tm) ** 2).mean()
    slope = ((x - x.mean(1, keepdims=True)) * (t - tm)).mean(1) / tvar
    icept = x.mean(1) - slope * tm
    resid = x - icept[:, None] - slope[:, None] * t
    h1, h2 = x[:, :32], x[:, 32:]
    k = np.arange(1, 9)
    ang = 2.0 * np.pi * np.outer(k, np.arange(32)) / 32.0
    cm, sm = np.cos(ang), np.sin(ang)
    M1 = np.hypot(h1 @ cm.T, -(h1 @ sm.T))
    M2 = np.hypot(h2 @ cm.T, -(h2 @ sm.T))
    c1 = (k * M1).sum(1) / np.maximum(M1.sum(1), 1e-12)
    c2 = (k * M2).sum(1) / np.maximum(M2.sum(1), 1e-12)
    er = np.log((M2 ** 2).sum(1) / np.maximum((M1 ** 2).sum(1), 1e-12) + 1e-12)
    F = [x.mean(1), x.std(1), x.min(1), x.max(1),
         np.abs(x - med[:, None]).max(1),
         np.abs(d1).max(1), np.abs(d1).mean(1), d1.std(1), np.abs(d2).max(1),
         h1.mean(1), h2.mean(1), h1.mean(1) - h2.mean(1),
         np.abs(resid).max(1), np.abs(resid).mean(1),
         M1[:, 0], M1[:, 1], M1[:, 2], M1[:, 3], M1[:, 4], M1[:, 5], M1[:, 6], M1[:, 7],
         M2[:, 0], M2[:, 1], M2[:, 2], M2[:, 3], M2[:, 4], M2[:, 5], M2[:, 6], M2[:, 7],
         np.abs(M1 - M2)[:, 0], np.abs(M1 - M2)[:, 1], np.abs(M1 - M2)[:, 2], np.abs(M1 - M2)[:, 3],
         np.abs(M1 - M2)[:, 4], np.abs(M1 - M2)[:, 5], np.abs(M1 - M2)[:, 6], np.abs(M1 - M2)[:, 7],
         c1, c2, er]
    return np.stack(F, axis=1)


def fit(F, y, l2):
    n, nf = F.shape
    w = np.zeros(nf)
    b = 0.0
    mw = np.zeros(nf); vw = np.zeros(nf); mb = 0.0; vb = 0.0
    wpos = n / (2.0 * max(y.sum(), 1))
    wneg = n / (2.0 * max(n - y.sum(), 1))
    cw = np.where(y == 1, wpos, wneg)
    for t in range(1, STEPS + 1):
        s = F @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) * cw
        gw = F.T @ g / n + l2 * w
        gb = g.mean()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return w, b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    C = card["classes"]
    F = features(X)
    n = len(y)
    ntr = n * 4 // 5  # tuning split = last 20% of train.in, file order
    mu = F[:ntr].mean(0)
    sd = F[:ntr].std(0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    Ztr, ytr, Ztu, ytu = Z[:ntr], y[:ntr], Z[ntr:], y[ntr:]
    best = None
    for l2 in L2S:
        w, b = fit(Ztr, ytr, l2)
        p = 1.0 / (1.0 + np.exp(-(Ztu @ w + b)))
        thr = np.arange(0.02, 0.99, 0.01)
        acc = ((p[:, None] >= thr[None, :]).astype(np.int64) == ytu.astype(np.int64)[:, None]).mean(0)
        i = int(acc.argmax())
        if best is None or acc[i] > best[0]:
            best = (acc[i], l2, float(thr[i]))
    _, l2, thr = best
    w, b = fit(Z, y, l2)  # final training on all of train.in with settings chosen on the tuning split
    W = np.zeros((C, len(mu)))
    W[1] = w
    bb = np.zeros(C)
    bb[1] = b
    out = struct.pack("<4i", MAGIC, D, len(mu), C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + bb.astype("<f4").tobytes()
    out += struct.pack("<f", thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featanom inference: ./infer weights.bin in.rec N
 * Recomputes the 41 handcrafted features per 64-byte window (identical definition to train.py),
 * z-scores with stored stats, sigmoid of the class-1 linear score, threshold to {0,1}.
 * Format: int32 magic 0x41464C31, d, nf, C; float32 mu[nf], sd[nf], W[C][nf], b[C], threshold. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 41
#define DLEN 64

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
    return x < y ? -1 : x > y ? 1 : 0;
}

static void feat64(const unsigned char *xi, double *ft) {
    double x[DLEN], d1[DLEN - 1], d2[DLEN - 2], med[64];
    double mean = 0, mn = 1e30, mx = -1e30;
    for (int i = 0; i < DLEN; i++) {
        x[i] = xi[i] * 8.0 / 255.0 - 4.0;
        mean += x[i];
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
        med[i] = x[i];
    }
    mean /= DLEN;
    double var = 0;
    for (int i = 0; i < DLEN; i++) var += (x[i] - mean) * (x[i] - mean);
    var /= DLEN;
    qsort(med, DLEN, sizeof(double), cmpd);
    double mmed = 0.5 * (med[31] + med[32]);
    double maxsp = 0;
    for (int i = 0; i < DLEN; i++) if (fabs(x[i] - mmed) > maxsp) maxsp = fabs(x[i] - mmed);
    double md1 = 0, ad1 = 0, vd1 = 0, maxd2 = 0;
    for (int i = 0; i < DLEN - 1; i++) {
        d1[i] = x[i + 1] - x[i];
        double a = fabs(d1[i]); if (a > md1) md1 = a; ad1 += a; vd1 += d1[i] * d1[i];
    }
    ad1 /= DLEN - 1; vd1 = sqrt(vd1 / (DLEN - 1) - ad1 * ad1);
    for (int i = 0; i < DLEN - 2; i++) {
        double v = fabs(x[i + 2] - 2.0 * x[i + 1] + x[i]);
        if (v > maxd2) maxd2 = v;
    }
    double m1 = 0, m2 = 0;
    for (int i = 0; i < 32; i++) { m1 += x[i]; m2 += x[32 + i]; }
    m1 /= 32.0; m2 /= 32.0;
    /* linear fit residual over t = 0..63 */
    double tm = 31.5, tvar = 0, num = 0;
    for (int i = 0; i < DLEN; i++) { tvar += (i - tm) * (i - tm); num += (i - tm) * (x[i] - mean); }
    double slope = num / tvar, icept = mean - slope * tm;
    double rmax = 0, rsum = 0;
    for (int i = 0; i < DLEN; i++) {
        double r = fabs(x[i] - icept - slope * i);
        if (r > rmax) rmax = r; rsum += r;
    }
    rsum /= DLEN;
    /* DFT magnitudes k=1..8 of each 32-sample half */
    double M1[8], M2[8], s1 = 0, s2 = 0, e1 = 0, e2 = 0;
    for (int k = 1; k <= 8; k++) {
        double re1 = 0, im1 = 0, re2 = 0, im2 = 0;
        for (int nn = 0; nn < 32; nn++) {
            double a = 2.0 * M_PI * k * nn / 32.0, c = cos(a), s = sin(a);
            re1 += x[nn] * c; im1 -= x[nn] * s;
            re2 += x[32 + nn] * c; im2 -= x[32 + nn] * s;
        }
        M1[k - 1] = sqrt(re1 * re1 + im1 * im1);
        M2[k - 1] = sqrt(re2 * re2 + im2 * im2);
        s1 += M1[k - 1]; s2 += M2[k - 1];
        e1 += M1[k - 1] * M1[k - 1]; e2 += M2[k - 1] * M2[k - 1];
    }
    int o = 0;
    ft[o++] = mean; ft[o++] = sqrt(var); ft[o++] = mn; ft[o++] = mx; ft[o++] = maxsp;
    ft[o++] = md1; ft[o++] = ad1; ft[o++] = vd1; ft[o++] = maxd2;
    ft[o++] = m1; ft[o++] = m2; ft[o++] = m1 - m2;
    ft[o++] = rmax; ft[o++] = rsum;
    for (int k = 0; k < 8; k++) ft[o++] = M1[k];
    for (int k = 0; k < 8; k++) ft[o++] = M2[k];
    for (int k = 0; k < 8; k++) ft[o++] = fabs(M1[k] - M2[k]);
    ft[o++] = (k_s(0, s1), 0.0); /* placeholder replaced below */
    o--; /* remove placeholder */
    double c1 = 0, c2 = 0;
    for (int k = 0; k < 8; k++) { c1 += (k + 1) * M1[k]; c2 += (k + 1) * M2[k]; }
    ft[o++] = c1 / (s1 > 1e-12 ? s1 : 1e-12);
    ft[o++] = c2 / (s2 > 1e-12 ? s2 : 1e-12);
    ft[o++] = log(e2 / (e1 > 1e-12 ? e1 : 1e-12) + 1e-12);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x41464C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], nf = hd[2], C = hd[3];
    if (d != DLEN || nf != NF || C != 2 || nf < 1 || C < 1 ||
        nw != 16 + 4L * (2L * nf + (long)C * nf + C + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + nf;
    const float *W = sd + nf;
    const float *b = W + (long)C * nf;
    const float *thr = b + C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double ft[NF], z[NF];
    unsigned char ob[1];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        feat64(xi, ft);
        double s = b[1];
        for (int j = 0; j < nf; j++) {
            z[j] = (ft[j] - (double)mu[j]) / (double)sd[j];
            s += (double)W[nf + j] * z[j];
        }
        double p = 1.0 / (1.0 + exp(-s));
        ob[0] = (unsigned char)(p >= (double)*thr ? 1 : 0);
        put_rec(stdout, ob, 1);
    }
    return 0;
}
```