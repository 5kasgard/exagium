```hypothesis
Family: label-statfeat — handcrafted window statistics + logistic regression with a tuned decision threshold.
The anomalies are mechanical: injected spikes (+-8 sd) show as extreme point deviations from the local median
and huge single-step differences; level shifts (+6 sd) show as first-half/second-half mean and roughness
asymmetry; frequency changes move spectral energy between DFT bins. So 19 interpretable features (mean, std,
top-2 median deviations, diff stats, half-window contrasts, 8 log DFT-bin energies, moving-average residual
stats, zero-crossing rate) should separate the classes far better than 64 raw ordinal bytes fed to a linear
table, which must discover these statistics itself from limited data (4000 rows, 9.5% positive). Training is
ridge-regularized Newton logistic (deterministic, no RNG, converges in a few steps); the decision threshold
is chosen on the card's tuning split (last 20% of train.in) to maximize accuracy, which matters for the
imbalanced 90/10 prior. Cost is one O(d) pass plus 8 partial DFTs per item, cheaper than an MLP and with a
244-byte weights file. Failure evidence: dev accuracy at or below label-linear's, or dev accuracy barely
above the 89.5% majority floor, would show the engineered features do not capture the injected anomalies.
```

```python
"""Statistical-feature logistic family for label tasks on fixed-size byte windows (MAGIC_SF11).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seedless, single thread)
Features per window (z = byte*(8/255)-4): mean, std, top-2 |z-median| in sd units, mean|diff|,
max|diff|/mean|diff|, first/second half mean contrast, roughness contrast, log energies of DFT bins
k=1..8, moving-average residual mean and peak ratio, zero-crossing rate. Ridge (1e-3) logistic fitted
by full-batch Newton (deterministic). Decision threshold tuned on the tuning split (last 20% of the
training records, file order). Weights: int32 magic 0x53463131, int32 F, int32 d; float32 mu[F], sd[F],
w[F], bias, thr."""
import json, math, struct, sys

import numpy as np

MAGIC, F, NK, EPS = 0x53463131, 19, 8, 1e-6


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(Xb):
    z = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = z.shape
    mid = d // 2
    mean = z.mean(1)
    std = z.std(1)
    med = np.median(z, axis=1, keepdims=True)
    dev = np.abs(z - med)
    a1 = dev.max(1)
    a2 = np.partition(dev, -2, axis=1)[:, -2]
    ad = np.abs(np.diff(z, axis=1))
    mad = ad.mean(1)
    dmax = ad.max(1)
    f7 = z[:, :mid].mean(1) - z[:, mid:].mean(1)
    f8 = ad[:, :mid - 1].mean(1) - ad[:, mid:].mean(1)
    t = np.arange(d)
    cols = [mean, std, a1 / (std + EPS), a2 / (std + EPS), mad, dmax / (mad + EPS), f7, f8]
    for k in range(1, NK + 1):
        ang = 2.0 * math.pi * k * t / d
        c, s = z @ np.cos(ang), z @ np.sin(ang)
        cols.append(np.log1p(c * c + s * s))
    zs = np.pad(z, ((0, 0), (2, 2)), mode="edge")
    sm = (zs[:, :-4] + zs[:, 1:-3] + zs[:, 2:-2] + zs[:, 3:-1] + zs[:, 4:]) / 5.0
    r = np.abs(z - sm)
    rm = r.mean(1)
    cols += [rm, r.max(1) / (rm + EPS)]
    zc = ((z[:, :-1] - med) * (z[:, 1:] - med) < 0).sum(1) / float(d - 1)
    cols.append(zc)
    return np.stack(cols, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    X = feats(Xb)
    mu = X.mean(0)
    sd = X.std(0)
    sd[sd < 1e-12] = 1.0
    A = np.hstack([(X - mu) / sd, np.ones((len(X), 1))])
    n = len(y)
    w = np.zeros(A.shape[1])
    lam = 1e-3
    for _ in range(30):
        p = 1.0 / (1.0 + np.exp(-(A @ w)))
        p = np.clip(p, 1e-9, 1 - 1e-9)
        g = A.T @ (p - y) / n
        g[:-1] += lam * w[:-1]
        H = (A * (p * (1 - p))[:, None]).T @ A / n
        H[:-1, :-1] += lam * np.eye(A.shape[1] - 1)
        H[np.arange(A.shape[1]), np.arange(A.shape[1])] += 1e-8
        step = np.linalg.solve(H, g)
        w -= step
        if np.max(np.abs(step)) < 1e-10:
            break
    sc = A @ w
    start = n - n // 5  # tuning split: last 20%, file order
    s_t, y_t = sc[start:], y[start:]
    thr, best = 0.5, -1.0
    if len(s_t):
        cand = np.unique(s_t)
        for t in np.concatenate([cand, [cand.max() + 1.0]]):
            acc = ((s_t >= t) == (y_t > 0.5)).mean()
            if acc > best:
                best, thr = acc, float(t)
    out = struct.pack("<iii", MAGIC, F, d)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes() + w[:F].astype("<f4").tobytes()
    out += struct.pack("<ff", w[F], thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Statistical-feature logistic (MAGIC_SF11): ./infer weights.bin in.rec N
 * Reads N fixed-length byte records, emits N one-byte class labels. Features must mirror
 * train.py exactly; score = w . ((f - mu)/sd) + bias; class = score >= thr.
 * Weights: int32 magic 0x53463131, int32 F, int32 d; float32 mu[F], sd[F], w[F], bias, thr. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 19
#define NK 8
#define MAGIC 0x53463131
#define EPS 1e-6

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw != 12L + 12L * F + 8) { fprintf(stderr, "bad weights size\n"); return 3; }
    int32_t magic, nf, d;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4); memcpy(&d, wb + 8, 4);
    if (magic != MAGIC || nf != F || d < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    const float *mu = (const float *)(wb + 12), *sd = mu + F, *w = sd + F;
    float bias, thr;
    memcpy(&bias, wb + 12 + 12 * F, 4);
    memcpy(&thr, wb + 12 + 12 * F + 4, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    long mid = d / 2;
    double *z = malloc(sizeof(double) * d), *zs = malloc(sizeof(double) * d);
    double *dev = malloc(sizeof(double) * d), *ad = malloc(sizeof(double) * d);
    double *ct = malloc(sizeof(double) * NK * d), *st = malloc(sizeof(double) * NK * d);
    if (!z || !zs || !dev || !ad || !ct || !st) { fprintf(stderr, "oom\n"); return 3; }
    for (int k = 0; k < NK; k++)
        for (int t = 0; t < d; t++) {
            double a = 2.0 * M_PI * (k + 1) * t / (double)d;
            ct[k * d + t] = cos(a); st[k * d + t] = sin(a);
        }
    double f[F];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double sum = 0.0;
        for (int j = 0; j < d; j++) { z[j] = xi[j] * (8.0 / 255.0) - 4.0; sum += z[j]; }
        double mean = sum / d, v = 0.0;
        for (int j = 0; j < d; j++) { double t = z[j] - mean; v += t * t; }
        double std = sqrt(v / d);
        memcpy(zs, z, sizeof(double) * d);
        for (int a = 1; a < d; a++) { double key = zs[a]; int b = a - 1;
            while (b >= 0 && zs[b] > key) { zs[b + 1] = zs[b]; b--; } zs[b + 1] = key; }
        double med = (zs[d / 2 - 1] + zs[d / 2]) / 2.0;
        double m1 = 0.0, m2 = 0.0;
        for (int j = 0; j < d; j++) {
            dev[j] = fabs(z[j] - med);
            if (dev[j] > m1) { m2 = m1; m1 = dev[j]; } else if (dev[j] > m2) m2 = dev[j];
        }
        double as = 0.0, amax = 0.0;
        for (int j = 0; j < d - 1; j++) {
            ad[j] = fabs(z[j + 1] - z[j]); as += ad[j];
            if (ad[j] > amax) amax = ad[j];
        }
        double mad = as / (d - 1);
        double h1 = 0.0, h2 = 0.0;
        for (int j = 0; j < mid; j++) h1 += z[j];
        for (int j = mid; j < d; j++) h2 += z[j];
        double f7 = h1 / mid - h2 / (double)(d - mid);
        double s1 = 0.0, s2 = 0.0;
        for (int j = 0; j < mid - 1; j++) s1 += ad[j];
        for (int j = mid; j < d - 1; j++) s2 += ad[j];
        double f8 = s1 / (mid - 1) - s2 / (double)(d - 1 - mid);
        for (int kk = 0; kk < NK; kk++) {
            double cs = 0.0, sn = 0.0;
            for (int t = 0; t < d; t++) { cs += z[t] * ct[kk * d + t]; sn += z[t] * st[kk * d + t]; }
            f[8 + kk] = log1p(cs * cs + sn * sn);
        }
        double rs = 0.0, rmax = 0.0;
        for (int j = 0; j < d; j++) {
            int lo = j >= 2 ? j - 2 : 0, hi = j + 2 < d ? j + 2 : d - 1;
            double sm = 0.0;
            for (int t = lo; t <= hi; t++) sm += z[t];
            sm /= (double)(hi - lo + 1);
            double r = fabs(z[j] - sm); rs += r;
            if (r > rmax) rmax = r;
        }
        double rm = rs / d;
        int zc = 0;
        for (int j = 0; j < d - 1; j++)
            if ((z[j] - med) * (z[j + 1] - med) < 0.0) zc++;
        f[0] = mean; f[1] = std; f[2] = m1 / (std + EPS); f[3] = m2 / (std + EPS);
        f[4] = mad; f[5] = amax / (mad + EPS); f[6] = f7; f[7] = f8;
        f[16] = rm; f[17] = rmax / (rm + EPS); f[18] = (double)zc / (double)(d - 1);
        double score = bias;
        for (int j = 0; j < F; j++) score += w[j] * ((f[j] - mu[j]) / sd[j]);
        unsigned char out = score >= (double)thr ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        (void)hdr;
        fwrite(&out, 1, 1, stdout);
        unsigned char lenb[4] = {1, 0, 0, 0};
        fwrite(lenb, 1, 4, stdout);
    }
    /* NOTE: to match the record protocol, each output is a 4-byte length then 1 byte. */
    return 0;
}
```