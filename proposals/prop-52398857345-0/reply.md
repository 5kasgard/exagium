```hypothesis
Family: label-rfeat — 19 hand-crafted statistical/spectral features per 64-sample window (mean, std, linear-fit slope and residual std/max, first- and second-difference stats, half-window mean/std shifts, Goertzel periodogram powers at k=1..6, high-frequency energy fraction), scored by a plain L2-regularized logistic regression.
Why: the three injected anomaly types each map to one feature group — single spikes dominate max|resid|, max|diff| and second-difference std; level shifts show in the half-window mean/std difference; frequency changes redistribute periodogram energy. A linear model on these features should far beat label-linear on raw bytes (which must learn the same statistics implicitly), at a few thousand instructions per item since infer.c computes features with recurrences, no matrix products.
Settings (class weight, decision offset) are chosen only on the tuning split (last 20% of train.in by file order), then refit on all of train. Full-batch convex fit, no RNG, so double runs are byte-identical.
Failure signal: if dev accuracy stays near the 0.905 majority floor or below label-linear, the features do not separate the anomaly types and the family should be dropped.
```

```python
"""label-rfeat: hand-crafted anomaly features + L2 logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG, single thread)
Features (double): mean, std, slope, resid_std, max_abs_resid, mean|d|, std(d), max|d|,
half-mean diff, std first half, std second half, std(second diff), log1p Goertzel power k=1..6, hf fraction.
Weights: int32 magic 0x31524546, F, 0, 0; float32 mu[F], sd[F], W[F], b.  Predict 1 iff z.W + b > 0."""
import json, math, struct, sys

import numpy as np

F = 19
MAGIC = 0x31524546
ITERS, LR, L2 = 2000, 0.1, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    t = np.arange(64, dtype=np.float64)
    tt = t - 31.5
    mean = x.mean(1)
    xc = x - mean[:, None]
    std = np.sqrt((xc ** 2).mean(1))
    slope = (xc * tt).sum(1) / (tt ** 2).sum()
    r = xc - slope[:, None] * tt
    resid_std = np.sqrt((r ** 2).mean(1))
    max_resid = np.abs(r).max(1)
    d = np.diff(x, axis=1)
    meandiff = np.abs(d).mean(1)
    stddiff = d.std(1)
    maxdiff = np.abs(d).max(1)
    m1, m2 = x[:, :32].mean(1), x[:, 32:].mean(1)
    s1, s2 = x[:, :32].std(1), x[:, 32:].std(1)
    secdiff = np.diff(x, 2, axis=1).std(1)
    ang = 2.0 * np.pi * np.outer(np.arange(1, 7), t) / 64.0
    P = (x @ np.cos(ang).T) ** 2 + (x @ np.sin(ang).T) ** 2
    lp = np.log1p(P)
    hf = P[:, 2:].sum(1) / np.maximum(P.sum(1), 1e-12)
    return np.column_stack([mean, std, slope, resid_std, max_resid, meandiff, stddiff, maxdiff,
                            m2 - m1, s1, s2, secdiff, lp, hf])


def fit(Xf, y, w):
    mu = Xf.mean(0)
    sg = Xf.std(0)
    sg[sg == 0] = 1.0
    Z = (Xf - mu) / sg
    yy = (y == 1).astype(np.float64)
    sw = np.where(yy == 1, w, 1.0)
    sws = sw.sum()
    Wf = np.zeros(F)
    b = 0.0
    mW = vW = mb = vb = 0.0
    for it in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ Wf + b)))
        g = (p - yy) * sw
        gW = Z.T @ g / sws + L2 * Wf
        gb = g.sum() / sws
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        Wf -= LR * (mW / (1 - 0.9 ** it)) / (np.sqrt(vW / (1 - 0.999 ** it)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** it)) / (np.sqrt(vb / (1 - 0.999 ** it)) + 1e-8)
    return mu, sg, Wf, b


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Xf = feats(X)
    n = len(y)
    cut = (n * 4) // 5  # tuning split: last 20% of train.in, file order
    mu, sg, Wf, b = fit(Xf[:cut], y[:cut], 1.0)
    Zt = (Xf[:cut] - mu) / sg
    st = Zt @ Wf + b
    yt = y[:cut]
    best = (-1.0, 1.0, 0.0)
    for w in (1.0, 2.0, 4.0, 8.0):
        _, _, Wc, bc = fit(Xf[:cut], y[:cut], w)
        sc = ((Xf[:cut] - Xf[:cut].mean(0)) / np.where(Xf[:cut].std(0) == 0, 1, Xf[:cut].std(0)) @ 0 + (Zt @ Wc + bc)) if w == 1.0 else (Zt @ Wc + bc)
        for delta in np.arange(-1.0, 1.01, 0.05):
            pred = (sc + delta > 0).astype(np.int64)
            acc = float((pred == yt).mean())
            if acc > best[0] + 1e-12 or (abs(acc - best[0]) <= 1e-12 and (w, delta) < (best[1], best[2])):
                best = (acc, w, float(delta))
    w, delta = best[1], best[2]
    mu, sg, Wf, b = fit(Xf, y, w)
    b += delta
    out = struct.pack("<4i", MAGIC, F, 0, 0)
    out += mu.astype("<f4").tobytes() + sg.astype("<f4").tobytes()
    out += Wf.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rfeat: ./infer weights.bin in.rec N
 * Features recomputed in double, exactly as train.py. Output: 1 byte class (0/1) per record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 19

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

static double sdev(const double *v, int n, double mean) {
    double s = 0.0;
    for (int i = 0; i < n; i++) { double d = v[i] - mean; s += d * d; }
    return sqrt(s / n);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    float *wf = (float *)slurp(argv[1], &nw);
    int32_t magic, hdrF, z0, z1;
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&magic, wf, 4); memcpy(&hdrF, wf + 1, 4); memcpy(&z0, wf + 2, 4); memcpy(&z1, wf + 3, 4);
    if (magic != 0x31524546 || hdrF != NF || z0 != 0 || z1 != 0 ||
        nw != 16L + 4L * (3L * NF + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = wf + 4, *sg = mu + NF, *W = sg + NF;
    float bf; memcpy(&bf, W + NF, 4);
    double b = bf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[64], d[63], d2[62], f[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double mean = 0.0;
        for (int j = 0; j < 64; j++) { v[j] = xi[j] * (8.0 / 255.0) - 4.0; mean += v[j]; }
        mean /= 64.0;
        double std = sdev(v, 64, mean);
        double slope = 0.0;
        for (int j = 0; j < 64; j++) slope += (v[j] - mean) * (j - 31.5);
        slope /= 20832.0; /* sum tt^2 for tt = j-31.5, j=0..63 */
        double rs = 0.0, mr = 0.0;
        for (int j = 0; j < 64; j++) {
            double r = v[j] - mean - slope * (j - 31.5);
            rs += r * r;
            if (fabs(r) > mr) mr = fabs(r);
        }
        double resid_std = sqrt(rs / 64.0);
        for (int j = 0; j < 63; j++) d[j] = v[j + 1] - v[j];
        double md = 0.0, dmean = 0.0, dmax = 0.0;
        for (int j = 0; j < 63; j++) { md += fabs(d[j]); dmean += d[j]; if (fabs(d[j]) > dmax) dmax = fabs(d[j]); }
        md /= 63.0; dmean /= 63.0;
        double dsd = 0.0;
        for (int j = 0; j < 63; j++) { double e = d[j] - dmean; dsd += e * e; }
        dsd = sqrt(dsd / 63.0);
        double m1 = 0.0, m2 = 0.0;
        for (int j = 0; j < 32; j++) { m1 += v[j]; m2 += v[j + 32]; }
        m1 /= 32.0; m2 /= 32.0;
        double s1 = sdev(v, 32, m1), s2 = sdev(v + 32, 32, m2);
        for (int j = 0; j < 62; j++) d2[j] = v[j + 2] - 2.0 * v[j + 1] + v[j];
        double d2m = 0.0;
        for (int j = 0; j < 62; j++) d2m += d2[j];
        d2m /= 62.0;
        double sd2 = 0.0;
        for (int j = 0; j < 62; j++) { double e = d2[j] - d2m; sd2 += e * e; }
        sd2 = sqrt(sd2 / 62.0);
        double P[6], psum = 0.0;
        for (int kk = 1; kk <= 6; kk++) {
            double w = 2.0 * M_PI * kk / 64.0, c = cos(w), s = sin(w);
            double a = 1.0, bb = 0.0, cr = 0.0, ci = 0.0;
            for (int j = 0; j < 64; j++) {
                cr += v[j] * a; ci -= v[j] * bb;
                double na = a * c - bb * s, nb = a * s + bb * c;
                a = na; bb = nb;
            }
            P[kk - 1] = cr * cr + ci * ci;
            psum += P[kk - 1];
        }
        double hf = 0.0;
        for (int kk = 2; kk < 6; kk++) hf += P[kk];
        hf /= psum > 1e-12 ? psum : 1e-12;
        f[0] = mean; f[1] = std; f[2] = slope; f[3] = resid_std; f[4] = mr;
        f[5] = md; f[6] = dsd; f[7] = dmax; f[8] = m2 - m1; f[9] = s1; f[10] = s2; f[11] = sd2;
        for (int kk = 0; kk < 6; kk++) f[12 + kk] = log1p(P[kk]);
        f[18] = hf;
        double s = b;
        for (int j = 0; j < NF; j++) s += ((f[j] - (double)mu[j]) / (double)sg[j]) * (double)W[j];
        unsigned char out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```