```hypothesis
Family: "anomaly-resid" — a task-specific feature extractor (robust residuals, level-shift statistic, second-difference stats, half-window spectral-ratio stats, kurtosis, linear-fit residual) feeding an L2-regularized logistic regression trained by deterministic Newton/IRLS in numpy.

Why it should beat label-linear here: the three injected anomaly types (spike ±8sd, level shift +6sd, frequency change) are exactly what these features measure — a spike is a huge med5 residual, a shift is a large split-mean difference, a frequency change makes the two half-window spectra disagree. A linear model on raw byte tables must learn these operators implicitly from 4000 noisy examples; here each feature is a near-sufficient statistic, so a handful of standardized features with a simple linear classifier should generalize better to the dev split.

Cost: ~12 features computed in O(64) per item (median5, prefix means, 2×15-point DFTs), far below a 64×256-table dot product per class, so ns/item should also drop.

Falsification: if dev accuracy of anomaly-resid is not above label-linear's (and not cheaper per item), the hand-crafted features miss whatever the table model captures (e.g. phase/shape cues), and the family fails.
```

```python
"""anomaly-resid: hand-crafted residual / level-shift / spectral features + L2 logistic
regression (Newton/IRLS), for the anomaly card (64 ordinal bytes per item).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, numpy only)
Weights format: int32 magic 0x44495352, int32 NF, int32 C; float32 mu[NF], sd[NF], w[NF], b.
infer.c recomputes the same features from raw bytes and z-scores them."""
import json, struct, sys

import numpy as np

D, NF, MAGIC = 64, 12, 0x44495352
LAM, ITERS = 0.1, 60


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(v):
    """v: (n,64) float64 decoded sample values -> (n,NF) features.
    0 max|v-med5|  1 mean|v-med5|  2 std  3 max split-mean shift/sd  4 max|d2|
    5 mean|d1|  6 max half-spectrum log ratio  7 half-spectrum l1 ratio
    8 range  9 kurtosis  10 max|linear-fit residual|  11 mean|d2|"""
    n = v.shape[0]
    F = np.zeros((n, NF))
    pad = np.pad(v, ((0, 0), (2, 2)), mode="edge")
    med = np.median(np.stack([pad[:, i:i + D] for i in range(5)]), axis=0)
    r = np.abs(v - med)
    F[:, 0] = r.max(1)
    F[:, 1] = r.mean(1)
    mu = v.mean(1, keepdims=True)
    sd = v.std(1, keepdims=True)
    F[:, 2] = sd[:, 0]
    c = np.cumsum(v, axis=1)
    tot = c[:, -1]
    best = np.zeros(n)
    for s in range(8, 57):
        m1 = c[:, s - 1] / s
        m2 = (tot - c[:, s - 1]) / (D - s)
        best = np.maximum(best, np.abs(m1 - m2) / (sd[:, 0] + 1e-9))
    F[:, 3] = best
    d1 = np.diff(v, axis=1)
    d2 = np.diff(v, 2, axis=1)
    F[:, 4] = np.abs(d2).max(1)
    F[:, 5] = np.abs(d1).mean(1)
    F[:, 11] = np.abs(d2).mean(1)
    A = np.fft.rfft(v[:, :32], axis=1)[:, 1:16]
    B = np.fft.rfft(v[:, 32:], axis=1)[:, 1:16]
    PA = (A * A.conj()).real
    PB = (B * B.conj()).real
    F[:, 6] = np.abs(np.log10(PA + 1e-3) - np.log10(PB + 1e-3)).max(1)
    F[:, 7] = np.abs(PA - PB).sum(1) / (PA.sum(1) + PB.sum(1) + 1e-9)
    F[:, 8] = v.max(1) - v.min(1)
    F[:, 9] = ((v - mu) ** 4).mean(1) / (sd[:, 0] ** 4 + 1e-9)
    t = np.arange(D, dtype=np.float64)
    tc = t - t.mean()
    vt = (tc * tc).sum()
    slope = ((v - mu) * tc).sum(1, keepdims=True) / vt
    res = v - mu - slope * tc
    F[:, 10] = np.abs(res).max(1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    raw = records(sys.argv[2])
    X = np.frombuffer(b"".join(raw), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float64)
    v = X * (8.0 / 255.0) - 4.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = v.shape[0]
    F = feats(v)
    fm, fs = F.mean(0), F.std(0)
    fs = np.where(fs < 1e-9, 1.0, fs)
    Z = np.concatenate([(F - fm) / fs, np.ones((n, 1))], axis=1)
    lam = np.concatenate([np.full(NF, LAM), [0.0]])
    w = np.zeros(NF + 1)
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w)))
        g = Z.T @ (p - y) / n + lam * w
        r = p * (1 - p) + 1e-6
        H = (Z * r[:, None]).T @ Z / n + np.diag(lam)
        step = np.linalg.solve(H, g)
        w = w - step
        if np.max(np.abs(step)) < 1e-10:
            break
    out = struct.pack("<3i", MAGIC, NF, int(card["classes"]))
    out += fm.astype("<f4").tobytes() + fs.astype("<f4").tobytes()
    out += w[:NF].astype("<f4").tobytes() + np.array([w[NF]], "<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anomaly-resid infer: ./infer weights.bin in.rec N
 * Recomputes the 12 features of train.py from each 64-byte record, z-scores with
 * stored stats, applies the logistic weights, writes one class byte per record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 12
#define MAGIC 0x44495352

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

static double med5(double *a) {
    for (int i = 1; i < 5; i++) {
        double x = a[i]; int j = i - 1;
        while (j >= 0 && a[j] > x) { a[j + 1] = a[j]; j--; }
        a[j + 1] = x;
    }
    return a[2];
}

static void features(const unsigned char *xb, double *f) {
    double v[D], pad[D + 4], c[D], d1[D - 1], d2[D - 2];
    for (int i = 0; i < D; i++) v[i] = xb[i] * (8.0 / 255.0) - 4.0;
    for (int i = 0; i < D + 4; i++) pad[i] = v[i < 2 ? 0 : (i > D + 1 ? D - 1 : i - 2)];
    double rmax = 0, rsum = 0;
    for (int i = 0; i < D; i++) {
        double w[5] = {pad[i], pad[i + 1], pad[i + 2], pad[i + 3], pad[i + 4]};
        double r = fabs(v[i] - med5(w));
        if (r > rmax) rmax = r;
        rsum += r;
    }
    f[0] = rmax; f[1] = rsum / D;
    double mu = 0, var = 0;
    for (int i = 0; i < D; i++) mu += v[i];
    mu /= D;
    for (int i = 0; i < D; i++) var += (v[i] - mu) * (v[i] - mu);
    var /= D;
    double sd = sqrt(var) + 1e-9;
    f[2] = sd;
    for (int i = 0; i < D; i++) c[i] = (i ? c[i - 1] : 0.0) + v[i];
    double shift = 0;
    for (int s = 8; s <= 56; s++) {
        double m1 = c[s - 1] / s, m2 = (c[D - 1] - c[s - 1]) / (D - s);
        double a = fabs(m1 - m2) / sd;
        if (a > shift) shift = a;
    }
    f[3] = shift;
    for (int i = 0; i < D - 1; i++) d1[i] = v[i + 1] - v[i];
    for (int i = 0; i < D - 2; i++) d2[i] = v[i + 2] - 2.0 * v[i + 1] + v[i];
    double d2max = 0, d2sum = 0, d1sum = 0;
    for (int i = 0; i < D - 2; i++) {
        double a = fabs(d2[i]);
        if (a > d2max) d2max = a;
        d2sum += a;
    }
    for (int i = 0; i < D - 1; i++) d1sum += fabs(d1[i]);
    f[4] = d2max; f[5] = d1sum / (D - 1); f[11] = d2sum / (D - 2);
    double PA[15], PB[15], pas = 0, pbs = 0, smax = 0;
    for (int k = 1; k <= 15; k++) {
        double ar = 0, ai = 0, br = 0, bi = 0;
        for (int i = 0; i < 32; i++) {
            double th = 2.0 * M_PI * k * i / 32.0;
            ar += v[i] * cos(th);      ai -= v[i] * sin(th);
            br += v[32 + i] * cos(th); bi -= v[32 + i] * sin(th);
        }
        PA[k - 1] = ar * ar + ai * ai;
        PB[k - 1] = br * br + bi * bi;
        pas += PA[k - 1]; pbs += PB[k - 1];
        double lr = fabs(log10(PA[k - 1] + 1e-3) - log10(PB[k - 1] + 1e-3));
        if (lr > smax) smax = lr;
    }
    f[6] = smax;
    double d = 0;
    for (int k = 0; k < 15; k++) d += fabs(PA[k] - PB[k]);
    f[7] = d / (pas + pbs + 1e-9);
    double mn = v[0], mx = v[0], m4 = 0;
    for (int i = 0; i < D; i++) {
        if (v[i] < mn) mn = v[i];
        if (v[i] > mx) mx = v[i];
        double e = v[i] - mu; double e4 = e * e * e * e;
        m4 += e4;
    }
    f[8] = mx - mn;
    f[9] = m4 / D / (var * var + 1e-9);
    double tc = 0, vtc = 0, cov = 0;
    for (int i = 0; i < D; i++) tc += i;
    tc -= (D - 1) / 2.0;
    for (int i = 0; i < D; i++) vtc += (i - tc) * (i - tc);
    for (int i = 0; i < D; i++) cov += (v[i] - mu) * (i - tc);
    double slope = cov / vtc, lmax = 0;
    for (int i = 0; i < D; i++) {
        double r = fabs(v[i] - mu - slope * (i - tc));
        if (r > lmax) lmax = r;
    }
    f[10] = lmax;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw != 12 + 4L * (3 * NF + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    int32_t magic, nf, cls;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4); memcpy(&cls, wb + 8, 4);
    if (magic != MAGIC || nf != NF || cls != 2) { fprintf(stderr, "bad weights\n"); return 3; }
    const float *mu = (const float *)(wb + 12);
    const float *sd = mu + NF;
    const float *w = sd + NF;
    const float *b = w + NF;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        double s = b[0];
        for (int j = 0; j < NF; j++) s += w[j] * ((f[j] - mu[j]) / sd[j]);
        unsigned char out = s > 0.0 ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```