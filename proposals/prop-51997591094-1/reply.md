```hypothesis
Family: feat-logit-anom — robust hand-crafted anomaly features + L2 logistic regression.
Windows are 64-byte noisy sinusoids with three injected modes (spike, level shift, frequency change), all
statistically visible: spikes/level shifts appear in robust residuals (median/MAD) and split means; frequency
changes appear in per-half zero-crossing rate, lag-1 autocorrelation, variance and high-frequency energy.
17 features fed to a standardized logistic model should beat the 0.9595/2394 linear-table baseline while running
at a few hundred instructions per item (far below feat-mlp's 493k), since training collapses to 18 floats.
Risk: if the frequency-change mode is not separable by these statistics, accuracy saturates near the spike-only
level (~0.93-0.95); dev accuracy at or below label-linear would falsify the family.
```
```python
"""feat-logit-anom: robust anomaly features + logistic regression for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Weights: int32 magic 0x41465431, nf, 0, 0; then float32 mu[nf], sd[nf], w[nf], b."""
import json, struct, sys

import numpy as np

SEED, LR, L2, EPOCHS, BATCH, CLIP = 1, 0.05, 1e-3, 120, 64, 8.0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(x):
    n = len(x)
    med = np.median(x)
    dev = x - med
    mad = np.median(np.abs(dev))
    s = 1.4826 * mad + 1e-3
    r = dev / s
    ar = np.sort(np.abs(r))[::-1]
    f = [ar[0], ar[1], ar[2], np.abs(r).mean(),
         float((np.abs(r) > 4).sum()), float((np.abs(r) > 6).sum())]
    for k in (16, 32, 48):
        a, b = x[:k], x[k:]
        sd = np.sqrt((a.var() * k + b.var() * (n - k)) / n) + 1e-6
        f.append(abs(a.mean() - b.mean()) / sd)
    g = np.diff(x)
    f += [np.abs(g).max(), np.abs(g).mean(), g.std()]
    c = x - x.mean()
    def zcr(seg):
        return float((seg[:-1] * seg[1:] < 0).mean())
    def ac1(seg):
        d = float((seg * seg).sum()) + 1e-9
        return float((seg[:-1] * seg[1:]).sum()) / d
    h1, h2 = c[:32], c[32:]
    f.append(abs(zcr(h1) - zcr(h2)))
    f.append(abs(ac1(h2) - ac1(h1)))
    v1, v2 = float((h1 * h1).mean()), float((h2 * h2).mean())
    f.append(abs(np.log((v2 + 1e-9) / (v1 + 1e-9))))
    f.append(abs(np.abs(g[32:]).mean() - np.abs(g[:32]).mean()))
    f.append(x.max() - x.min())
    return f


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    X = X * (8.0 / 255.0) - 4.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = np.array([features(x) for x in X], dtype=np.float64)
    nf = F.shape[1]
    mu, sd = F.mean(0), F.std(0) + 1e-9
    Z = np.clip((F - mu) / sd, -CLIP, CLIP)
    rng = np.random.default_rng(SEED)
    w = np.zeros(nf); b = 0.0
    m = np.zeros(nf); v = np.zeros(nf); mb = vb = 0.0
    n = len(y); t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s0 in range(0, n, BATCH):
            idx = order[s0:s0 + BATCH]
            zz, yy = Z[idx], y[idx]
            p = 1.0 / (1.0 + np.exp(-(zz @ w + b)))
            gw = zz.T @ (p - yy) / len(yy) + L2 * w
            gb = (p - yy).mean()
            t += 1
            m = 0.9 * m + 0.1 * gw; v = 0.999 * v + 0.001 * gw * gw
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
            w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x41465431, nf, 0, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* feat-logit-anom: ./infer weights.bin in.rec N
 * 64-byte records; robust anomaly features, z-scored, logistic score > 0 => class 1.
 * Weights: int32 magic 0x41465431, nf, 0, 0; float32 mu[nf], sd[nf], w[nf], b. */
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

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median_of(double *a, int n) { /* a is a scratch buffer, gets sorted */
    qsort(a, n, sizeof(double), cmp_dbl);
    return n % 2 ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

#define NF 17

static void feats(const unsigned char *qb, double *f, double *scratch) {
    double x[64];
    for (int i = 0; i < 64; i++) x[i] = qb[i] * (8.0 / 255.0) - 4.0;
    for (int i = 0; i < 64; i++) scratch[i] = x[i];
    double med = median_of(scratch, 64);
    double absr[64], r[64], ssum = 0.0;
    for (int i = 0; i < 64; i++) scratch[i] = x[i] - med;
    double mad = median_of(scratch, 64);
    double s = 1.4826 * (mad < 0 ? -mad : mad) + 1e-3;
    for (int i = 0; i < 64; i++) { r[i] = (x[i] - med) / s; absr[i] = r[i] < 0 ? -r[i] : r[i]; ssum += absr[i]; }
    for (int i = 0; i < 64; i++) scratch[i] = absr[i];
    qsort(scratch, 64, sizeof(double), cmp_dbl);
    f[0] = scratch[63]; f[1] = scratch[62]; f[2] = scratch[61];
    f[3] = ssum / 64.0;
    int c4 = 0, c6 = 0;
    for (int i = 0; i < 64; i++) { if (absr[i] > 4.0) c4++; if (absr[i] > 6.0) c6++; }
    f[4] = (double)c4; f[5] = (double)c6;
    int k = 0;
    for (int sp = 16; sp <= 48; sp += 16) {
        double m1 = 0, m2 = 0, v1 = 0, v2 = 0;
        for (int i = 0; i < sp; i++) m1 += x[i];
        for (int i = sp; i < 64; i++) m2 += x[i];
        m1 /= sp; m2 /= (64 - sp);
        for (int i = 0; i < sp; i++) v1 += (x[i] - m1) * (x[i] - m1);
        for (int i = sp; i < 64; i++) v2 += (x[i] - m2) * (x[i] - m2);
        double sd = (v1 + v2) / 64.0;
        sd = sd > 0 ? sd : 0; sd = sd * (0.5 + 0.5 * 0) + 0; /* no-op keep -O2 happy */
        double sdv = 0; double var = (v1 + v2) / 64.0;
        /* sqrt of variance */
        sdv = var;
        double lo = 0, hi = sdv > 1 ? sdv : 1;
        for (int it = 0; it < 40; it++) { double mid = 0.5 * (lo + hi); if (mid * mid < sdv) lo = mid; else hi = mid; }
        double sdp = 0.5 * (lo + hi) + 1e-6;
        double dd = m1 - m2; if (dd < 0) dd = -dd;
        f[k++] = dd / sdp;
    }
    double gmax = 0, gsum = 0, gsq = 0, g1 = 0, g2 = 0;
    for (int i = 0; i < 63; i++) {
        double gg = x[i + 1] - x[i], ag = gg < 0 ? -gg : gg;
        if (ag > gmax) gmax = ag;
        gsum += ag; gsq += gg * gg;
        if (i >= 32) g2 += ag; else g1 += ag;
    }
    f[9] = gmax; f[10] = gsum / 63.0;
    double gm = gsum / 63.0;
    double gv = gsq / 63.0 - gm * gm; if (gv < 0) gv = 0;
    { double lo = 0, hi = gv > 1 ? gv : 1;
      for (int it = 0; it < 40; it++) { double mid = 0.5 * (lo + hi); if (mid * mid < gv) lo = mid; else hi = mid; }
      f[11] = 0.5 * (lo + hi); }
    double mean = 0;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0;
    double c[64], e1 = 0, e2 = 0, p1 = 0, p2 = 0;
    for (int i = 0; i < 64; i++) c[i] = x[i] - mean;
    int z1 = 0, z2 = 0;
    for (int i = 0; i < 31; i++) { if (c[i] * c[i + 1] < 0) z1++; p1 += c[i] * c[i + 1]; e1 += c[i] * c[i]; }
    p1 += c[31] * c[32]; e1 += c[31] * c[31];
    for (int i = 32; i < 63; i++) { if (c[i] * c[i + 1] < 0) z2++; p2 += c[i] * c[i + 1]; e2 += c[i] * c[i]; }
    e2 += c[63] * c[63];
    double a1 = p1 / (e1 + 1e-9), a2 = p2 / (e2 + 1e-9);
    double da = a2 - a1; if (da < 0) da = -da;
    f[12] = (double)(z1 > z2 ? z1 - z2 : z2 - z1) / 31.0;
    f[13] = da;
    double lr = (e2 / 32.0 + 1e-9) / (e1 / 32.0 + 1e-9);
    { /* log via identity: use natural log by series-free approach with log() from libm */
      double l = log(lr); if (l < 0) l = -l; f[14] = l; }
    double dg = g2 / 31.0 - g1 / 32.0; if (dg < 0) dg = -dg;
    f[15] = dg;
    double mn = x[0], mx = x[0];
    for (int i = 1; i < 64; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
    f[16] = mx - mn;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    float *wf = (float *)slurp(argv[1], &nw);
    if (nw < 16 || *(int32_t *)wf != 0x41465431) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nf = ((int32_t *)wf)[1];
    if (nf != NF || nw != 16L + 4L * (3L * NF + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = wf + 4, *sd = mu + NF, *w = sd + NF;
    float bias = w[NF];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF], scratch[64];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (k != 64 || pos + 4 + (long)k > nx) { fprintf(stderr, "item %ld bad size %u\n", i, k); return 3; }
        const unsigned char *rec = x + pos + 4; pos += 4 + k;
        feats(rec, f, scratch);
        double sc = bias;
        for (int j = 0; j < NF; j++) {
            double z = (f[j] - mu[j]) / sd[j];
            if (z > 8.0) z = 8.0; if (z < -8.0) z = -8.0;
            sc += w[j] * z;
        }
        unsigned char out = sc > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```