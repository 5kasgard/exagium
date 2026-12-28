```hypothesis
Family: label-featlr — hand-crafted time-series anomaly features (differences, median-filter residuals,
half-window mean/std/zero-crossing shifts, per-half DFT amplitude comparisons, quarter-window dominant
frequency changes) fed to a standardized logistic regression.
Why: this task's anomalies (spike = second-difference outlier, level shift = half-mean shift, frequency
change = half/quarter spectrum shift) are precisely captured by these features; label-linear on raw bytes
must learn them implicitly through a lookup table, which needs far more capacity. Features make the
decision boundary nearly linear, so a small logistic model should beat it on accuracy at a fraction of
the per-item cost (O(64) double math vs 64x256 table lookups).
Falsification: if dev accuracy of featlr is <= label-linear's dev accuracy (or <= the 89.5% majority
floor), the feature set does not separate the anomaly types and this family fails.
```

```python
"""label-featlr: hand-crafted time-series anomaly features + standardized logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Feature extractor (double precision, identical math in infer.c):
  x = byte*8/255 - 4; first/second differences; median-filter(5) residuals; half-window mean/std/
  zero-crossing-rate shifts; per-half DFT amplitudes (K=8) comparison; quarter-window dominant
  frequency changes; full-window spectral spread.
Weights file: int32 magic 0x464C5231, F, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, EPOCHS = 1, 0.1, 1e-3, 400
K_HALF = 8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(b):
    n = len(b)
    x = np.array(b, dtype=np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.diff(x)
    d2 = np.diff(d1)
    # median filter of width 5 (edge-clamped)
    pad = np.concatenate([np.full(2, x[0]), x, np.full(2, x[-1])])
    med = np.median(np.stack([pad[i:i + n] for i in range(5)]), axis=0)
    r = x - med
    h = n // 2
    m1, m2 = x[:h].mean(), x[h:].mean()
    s1, s2 = x[:h].std(), x[h:].std()
    zc = lambda v: float(np.mean((v[1:] - v[:-1] > 0) != (v[1:] - m1 if v is x[:h] else v[1:] - m2 > 0)))
    def zcr(v, mu):
        s = v - mu
        return float(np.sum(s[1:] * s[:-1] < 0) / (len(v) - 1))
    z1, z2 = zcr(x[:h], m1), zcr(x[h:], m2)
    # per-half DFT amplitudes at k=1..K_HALF
    t = np.arange(h, dtype=np.float64)
    def amps(v):
        return np.array([math.hypot(float(np.sum(v * np.cos(2 * math.pi * k * t / h))),
                                    float(np.sum(v * np.sin(2 * math.pi * k * t / h)))) for k in range(1, K_HALF + 1)])
    a1, a2 = amps(x[:h] - m1), amps(x[h:] - m2)
    da = np.abs(a1 - a2)
    # quarter-window dominant frequencies
    q = n // 4
    def dom(v):
        tq = np.arange(q, dtype=np.float64)
        cs = [abs(float(np.sum(v * np.exp(-2j * math.pi * k * tq / q)))) for k in range(1, 9)]
        return int(np.argmax(cs))
    dq = [dom(x[i * q:(i + 1) * q]) for i in range(4)]
    nchange = sum(1 for i in range(3) if dq[i] != dq[i + 1])
    af = amps(x - x.mean())
    spread = float((af.sum() - af.max()) / (af.max() + 1e-9))
    sd1 = d1.std() + 1e-9
    skew = float(np.mean(((d1 - d1.mean()) / sd1) ** 3))
    f = [float(np.abs(d1).max()), float(np.abs(d2).max()), float(np.abs(d1).mean()),
         float(x.std()), abs(m2 - m1), abs(s2 - s1) / (s1 + s2 + 1e-9),
         float(np.abs(r).max()), float(r.std()), z1, z2, abs(z1 - z2),
         float(da.sum() / (a1.sum() + a2.sum() + 1e-9)), float(da.max() / (0.5 * (a1 + a2) + 1e-9).max()),
         float(nchange), spread, skew, float(np.abs(d2).mean())]
    return f


def main():
    card = json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Xf = np.array([feats(r) for r in recs])  # (n, F)
    n, F = Xf.shape
    mu = Xf.mean(axis=0)
    sd = Xf.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = (Xf - mu) / sd
    rng = np.random.default_rng(SEED)
    W = np.zeros((F, C))
    b = np.zeros(C)
    pw = float((y == 0).mean() / max((y == 1).mean(), 1e-9))
    wts = np.where(y == 1, pw, 1.0)
    wts = wts / wts.mean()
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, EPOCHS + 1):
        S = Z @ W + b
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        Pw = P * wts[:, None]
        Pw[np.arange(n), y] -= wts
        gW = Z.T @ Pw / n + L2 * W
        gb = Pw.mean(axis=0)
        for arr, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            arr -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x464C5231, F, C, 64)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlr: ./infer weights.bin in.rec N — hand-crafted features + linear classifier.
 * Weights: int32 magic 0x464C5231, F, C, d(=64); float32 mu[F], sd[F], W[F][C], b[C].
 * Output: one record per input: 4-byte LE length 1, then the class byte. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define KH 8

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static void put_rec(FILE *f, unsigned char c) {
    unsigned char h[4] = {1, 0, 0, 0};
    fwrite(h, 1, 4, f); fwrite(&c, 1, 1, f);
}

static double amps_k(const double *v, int n, int k) {
    double c = 0, s = 0;
    for (int i = 0; i < n; i++) {
        double a = 2.0 * M_PI * k * i / n;
        c += v[i] * cos(a); s += v[i] * sin(a);
    }
    return sqrt(c * c + s * s);
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void features(const unsigned char *b, int n, double *f) {
    double x[64], d1[63], d2[62], med[64], r[64];
    for (int i = 0; i < n; i++) x[i] = b[i] * (8.0 / 255.0) - 4.0;
    for (int i = 0; i < n - 1; i++) d1[i] = x[i + 1] - x[i];
    for (int i = 0; i < n - 2; i++) d2[i] = d1[i + 1] - d1[i];
    double pad[68];
    pad[0] = pad[1] = x[0];
    for (int i = 0; i < n; i++) pad[i + 2] = x[i];
    pad[n + 2] = pad[n + 3] = x[n - 1];
    for (int i = 0; i < n; i++) {
        double w[5];
        for (int j = 0; j < 5; j++) w[j] = pad[i + j];
        qsort(w, 5, sizeof(double), cmpd);
        med[i] = w[2];
    }
    for (int i = 0; i < n; i++) r[i] = x[i] - med[i];
    int h = n / 2, q = n / 4;
    double m1 = 0, m2 = 0, s1 = 0, s2 = 0, mx = 0, xs = 0;
    for (int i = 0; i < h; i++) m1 += x[i]; m1 /= h;
    for (int i = h; i < n; i++) m2 += x[i]; m2 /= (n - h);
    for (int i = 0; i < h; i++) s1 += (x[i] - m1) * (x[i] - m1); s1 = sqrt(s1 / h);
    for (int i = h; i < n; i++) s2 += (x[i] - m2) * (x[i] - m2); s2 = sqrt(s2 / (n - h));
    double xm = 0;
    for (int i = 0; i < n; i++) xm += x[i]; xm /= n;
    for (int i = 0; i < n; i++) { mx += (x[i] - xm) * (x[i] - xm); xs += fabs(r[i]); }
    double sdx = sqrt(mx / n);
    double rmax = 0, rs = 0;
    for (int i = 0; i < n; i++) { if (fabs(r[i]) > rmax) rmax = fabs(r[i]); rs += r[i] * r[i]; }
    double rsd = sqrt(rs / n);
    int z1 = 0, z2 = 0;
    for (int i = 1; i < h; i++) if ((x[i] - m1) * (x[i - 1] - m1) < 0) z1++;
    for (int i = h + 1; i < n; i++) if ((x[i] - m2) * (x[i - 1] - m2) < 0) z2++;
    double zr1 = z1 / (double)(h - 1), zr2 = z2 / (double)(n - h - 1);
    double v1[32], v2[32];
    for (int i = 0; i < h; i++) { v1[i] = x[i] - m1; v2[i] = x[h + i] - m2; }
    double a1[KH], a2[KH], da[KH], sa1 = 0, sa2 = 0, damax = 0, dsum = 0;
    for (int k = 0; k < KH; k++) {
        a1[k] = amps_k(v1, h, k + 1); a2[k] = amps_k(v2, h, k + 1);
        da[k] = fabs(a1[k] - a2[k]);
        sa1 += a1[k]; sa2 += a2[k]; dsum += da[k];
        if (da[k] / (0.5 * (a1[k] + a2[k]) + 1e-9) > damax) damax = da[k] / (0.5 * (a1[k] + a2[k]) + 1e-9);
    }
    int dq[4];
    for (int s = 0; s < 4; s++) {
        int best = 0; double bv = -1;
        for (int k = 0; k < 8; k++) {
            double a = amps_k(x + s * q, q, k + 1);
            if (a > bv) { bv = a; best = k; }
        }
        dq[s] = best;
    }
    int nch = 0;
    for (int s = 0; s < 3; s++) if (dq[s] != dq[s + 1]) nch++;
    double vf[64], vm = 0, afull[KH], fmax = 0, asum = 0;
    for (int i = 0; i < n; i++) { vf[i] = x[i] - xm; vm += d1[i]; }
    vm /= (n - 1);
    double sd1 = 0;
    for (int i = 0; i < n - 1; i++) sd1 += (d1[i] - vm) * (d1[i] - vm);
    sd1 = sqrt(sd1 / (n - 1)) + 1e-9;
    double sk = 0, d2max = 0, d2s = 0;
    for (int i = 0; i < n - 1; i++) { double z = (d1[i] - vm) / sd1; sk += z * z * z; }
    sk /= (n - 1);
    for (int i = 0; i < n - 2; i++) { if (fabs(d2[i]) > d2max) d2max = fabs(d2[i]); d2s += fabs(d2[i]); }
    for (int k = 0; k < KH; k++) { afull[k] = amps_k(vf, n, k + 1); if (afull[k] > fmax) fmax = afull[k]; asum += afull[k]; }
    double spread = (asum - fmax) / (fmax + 1e-9);
    f[0] = fabs(d1[0]); for (int i = 1; i < n - 1; i++) if (fabs(d1[i]) > f[0]) f[0] = fabs(d1[i]);
    f[1] = d2max; f[2] = 0; for (int i = 0; i < n - 1; i++) f[2] += fabs(d1[i]); f[2] /= (n - 1);
    f[3] = sdx; f[4] = fabs(m2 - m1); f[5] = fabs(s2 - s1) / (s1 + s2 + 1e-9);
    f[6] = rmax; f[7] = rsd; f[8] = zr1; f[9] = zr2; f[10] = fabs(zr1 - zr2);
    f[11] = dsum / (sa1 + sa2 + 1e-9); f[12] = damax; f[13] = (double)nch;
    f[14] = spread; f[15] = sk; f[16] = d2s / (n - 2);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "FLR1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t F = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t C = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    int32_t d = wb[12] | wb[13] << 8 | wb[14] << 16 | (int32_t)wb[15] << 24;
    if (F < 1 || F > 4096 || C < 1 || C > 256 || d != 64 ||
        nw != 16L + 4L * (2L * F + (long)F * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16), *sd = mu + F, *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[64], sc[256];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(x + pos + 4, d, f);
        pos += 4 + k;
        for (int c = 0; c < C; c++) sc[c] = b[c];
        for (int j = 0; j < F; j++) {
            double z = ((float)f[j] - mu[j]) / sd[j];
            for (int c = 0; c < C; c++) sc[c] += z * (double)W[(long)j * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, best);
    }
    return 0;
}
```