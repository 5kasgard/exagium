```hypothesis
Family: label-featlog — hand-crafted signal-statistics features + balanced logistic regression.
Anomalies here are spikes, level shifts, and frequency changes on noisy sinusoids; these are exactly
what cheap robust descriptors capture (max/mean |first and second differences|, moving-average
residual exceedances, half-window mean/std drift, zero-crossing-rate split, kurtosis, max z-score,
and split-half DFT dominant-frequency mismatch). A linear model on ~33 such features should beat a
raw-byte linear table (label-linear), which must learn the same statistics from one-hot tables.
Inference is a single 33-dot-product, so cost per item is far below label-linear's 64x256 table walk.
Failure mode: if dev accuracy <= label-linear's or the engineered features miss the injected anomaly
types, the family does not help and should be dropped.
```

```python
"""label-featlog: engineered signal features + balanced logistic regression for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features (33, computed identically in infer.c, doubles throughout): window stats, diff stats,
moving-average-5 residual stats, half-window drift, zero-crossing split, kurtosis, max z-scores,
spike counts, DFT dominant-frequency full/split-half features.
Weights: int32 magic 0x46454331, F, C; float32 mu[F], sd[F], W[F*C], b[C]."""
import json, struct, sys

import numpy as np

SEED = 1
EPOCHS, LR, L2 = 2000, 0.1, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = X.astype(np.float64) / 255.0
    n, d = X.shape
    h = d // 2
    mean = X.mean(1); std = X.std(1); mn = X.min(1); mx = X.max(1)
    F = [mean, std, mn, mx, mx - mn]
    d1 = np.diff(X, axis=1)                      # n x (d-1)
    d2 = np.diff(X, 2, axis=1)                   # n x (d-2)
    F += [np.abs(d1).max(1), np.abs(d1).mean(1), d1.mean(1),
          np.abs(d2).max(1), np.abs(d2).mean(1)]
    c = np.cumsum(np.hstack([np.zeros((n, 1)), X]), axis=1)
    sm = (c[:, 4:] - c[:, :-4]) / 5.0            # full 5-windows starting at 0..d-5
    r = X[:, 2:d - 2] - sm                       # residual at indices 2..d-3
    ar = np.abs(r)
    F += [ar.mean(1), ar.max(1), (ar > 0.06).sum(1), (ar > 0.12).sum(1), r.mean(1)]
    F += [X[:, :h].mean(1) - X[:, h:].mean(1)]
    s1 = X[:, :h].std(1); s2 = X[:, h:].std(1)
    F += [np.log((s1 + 1e-6) / (s2 + 1e-6))]
    dev = X - mean[:, None]
    zc = (dev[:, :-1] * dev[:, 1:]) < 0
    z1 = zc[:, :h].sum(1); z2 = zc[:, h:].sum(1)
    F += [z1, z2, np.abs(z1 - z2)]
    ad = np.abs(d1)
    F += [ad[:, :h].mean(1), ad[:, h:].mean(1), np.abs(ad[:, :h].mean(1) - ad[:, h:].mean(1))]
    F += [((dev) ** 4).mean(1) / (std ** 4 + 1e-12) - 3.0,
          (mx - mean) / (std + 1e-9), (mean - mn) / (std + 1e-9)]
    F += [(d1 > 0.06).sum(1), (d1 < -0.06).sum(1)]

    def dom(a):
        A = np.abs(np.fft.rfft(a, axis=1))[:, 1:]
        return A.argmax(1) + 1, A.max(1) / (np.abs(a).sum(1) + 1e-9)

    k0, p0 = dom(X); k1, _ = dom(X[:, :h]); k2, _ = dom(X[:, h:])
    F += [k0, k1, k2, np.minimum(np.abs(k1 - k2), h - np.abs(k1 - k2)), np.log(p0 + 1e-9)]
    return np.stack(F, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Fm = feats(X)
    n, F = Fm.shape
    mu = Fm.mean(0)
    sd = Fm.std(0); sd[sd == 0] = 1.0
    Z = (Fm - mu) / sd
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    w = (n / (C * np.maximum(cnt, 1.0)))[y]
    sw = w.sum()
    rng = np.random.default_rng(SEED)
    W = np.zeros((F, C)); b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, EPOCHS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ W + b)))
        g = w[:, None] * (p - np.eye(C)[y])
        gW = Z.T @ g / sw + L2 * W
        gb = g.sum(0) / sw
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", 0x46454331, F, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlog infer: ./infer weights.bin in.rec N
 * Recomputes the 33 engineered features per 64-byte window (see train.py) and outputs the argmax
 * class byte. Format: int32 magic 0x46454331, F, C; float32 mu[F], sd[F], W[F*C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 64
#define MAXF 40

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

/* dominant DFT bin (magnitude, bins 1..nb-1) of first m samples; also max magnitude / sum|x| */
static int dom_bin(const double *v, int m, double *pout) {
    int nb = m / 2 + 1, bk = 1;
    double bm = -1.0, sum = 0.0;
    for (int i = 0; i < m; i++) sum += fabs(v[i]);
    for (int k = 1; k < nb; k++) {
        double re = 0.0, im = 0.0;
        for (int i = 0; i < m; i++) {
            double a = 2.0 * M_PI * k * i / m;
            re += v[i] * cos(a);
            im -= v[i] * sin(a);
        }
        double mg = sqrt(re * re + im * im);
        if (mg > bm) { bm = mg; bk = k; }
    }
    *pout = bm / (sum + 1e-9);
    return bk;
}

static void features(const unsigned char *xb, int d, double *f) {
    double v[MAXD], d1[MAXD], d2[MAXD], r[MAXD];
    int h = d / 2;
    double mean = 0, mn = 1e9, mx = -1e9;
    for (int i = 0; i < d; i++) { v[i] = xb[i] / 255.0; mean += v[i]; if (v[i] < mn) mn = v[i]; if (v[i] > mx) mx = v[i]; }
    mean /= d;
    double var = 0;
    for (int i = 0; i < d; i++) var += (v[i] - mean) * (v[i] - mean);
    double std = sqrt(var / d);
    f[0] = mean; f[1] = std; f[2] = mn; f[3] = mx; f[4] = mx - mn;
    double mxd1 = 0, sd1 = 0, sd1s = 0, mxd2 = 0, sd2 = 0;
    for (int i = 0; i < d - 1; i++) {
        d1[i] = v[i + 1] - v[i];
        double a = fabs(d1[i]); sd1 += a; sd1s += d1[i]; if (a > mxd1) mxd1 = a;
    }
    for (int i = 0; i < d - 2; i++) {
        d2[i] = v[i + 2] - 2.0 * v[i + 1] + v[i];
        double a = fabs(d2[i]); sd2 += a; if (a > mxd2) mxd2 = a;
    }
    f[5] = mxd1; f[6] = sd1 / (d - 1); f[7] = sd1s / (d - 1);
    f[8] = mxd2; f[9] = sd2 / (d - 2);
    /* moving-average-5 residual at indices 2..d-3 */
    double sr = 0, mr = 0, smr = 0; int cr6 = 0, cr12 = 0, nr = 0;
    for (int i = 2; i <= d - 3; i++) {
        double s = (v[i - 2] + v[i - 1] + v[i] + v[i + 1] + v[i + 2]) / 5.0;
        r[i] = v[i] - s;
        double a = fabs(r[i]); sr += a; smr += r[i]; if (a > mr) mr = a;
        if (a > 0.06) cr6++;
        if (a > 0.12) cr12++;
        nr++;
    }
    f[10] = sr / nr; f[11] = mr; f[12] = cr6; f[13] = cr12; f[14] = smr / nr;
    double m1 = 0, m2 = 0;
    for (int i = 0; i < h; i++) m1 += v[i];
    for (int i = h; i < d; i++) m2 += v[i];
    m1 /= h; m2 /= (d - h);
    f[15] = m1 - m2;
    double v1 = 0, v2 = 0;
    for (int i = 0; i < h; i++) v1 += (v[i] - m1) * (v[i] - m1);
    for (int i = h; i < d; i++) v2 += (v[i] - m2) * (v[i] - m2);
    double s1 = sqrt(v1 / h), s2 = sqrt(v2 / (d - h));
    f[16] = log((s1 + 1e-6) / (s2 + 1e-6));
    int z1 = 0, z2 = 0;
    for (int i = 0; i < h; i++) if ((v[i] - mean) * (v[i + 1] - mean) < 0) z1++;
    for (int i = h; i < d - 1; i++) if ((v[i] - mean) * (v[i + 1] - mean) < 0) z2++;
    f[17] = z1; f[18] = z2; f[19] = fabs((double)z1 - z2);
    double a1 = 0, a2 = 0;
    for (int i = 0; i < h; i++) a1 += fabs(d1[i]);
    for (int i = h; i < d - 1; i++) a2 += fabs(d1[i]);
    a1 /= h; a2 /= (d - 1 - h);
    f[20] = a1; f[21] = a2; f[22] = fabs(a1 - a2);
    double k4 = 0;
    for (int i = 0; i < d; i++) { double e = v[i] - mean; k4 += e * e * e * e; }
    f[23] = (k4 / d) / (std * std * std * std + 1e-12) - 3.0;
    f[24] = (mx - mean) / (std + 1e-9);
    f[25] = (mean - mn) / (std + 1e-9);
    int du = 0, dd = 0;
    for (int i = 0; i < d - 1; i++) { if (d1[i] > 0.06) du++; if (d1[i] < -0.06) dd++; }
    f[26] = du; f[27] = dd;
    double p0, ptmp;
    int k0 = dom_bin(v, d, &p0);
    int k1 = dom_bin(v, h, &ptmp);
    int k2 = dom_bin(v + h, d - h, &ptmp);
    f[28] = k0; f[29] = k1; f[30] = k2;
    f[31] = fabs((double)k1 - k2) < (h - fabs((double)k1 - k2)) ? fabs((double)k1 - k2) : h - fabs((double)k1 - k2);
    f[32] = log(p0 + 1e-9);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x46454331) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F < 1 || F > MAXF || C < 1 || C > 256 || nw != 12L + 4L * (2 * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 3), *sd = mu + F, *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[MAXF], sc[256];
    unsigned char hdr[4];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        features(xi, (int)k, f);
        for (int c = 0; c < C; c++) sc[c] = b[c];
        for (int j = 0; j < F; j++) {
            double z = (f[j] - mu[j]) / sd[j];
            for (int c = 0; c < C; c++) sc[c] += z * W[(long)j * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        hdr[0] = 1; hdr[1] = 0; hdr[2] = 0; hdr[3] = 0;
        fwrite(hdr, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```