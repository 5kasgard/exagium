```hypothesis
Family: label-sigfeat — a fixed hand-crafted signal-feature extractor (robust spike/level/frequency statistics)
plus a linear softmax model, for byte-coded fixed-length waveform windows.

Why it should win: label-linear sees only per-byte z-scored tables, so a linear map over raw samples is a poor
match for "one injected spike", "level shift anywhere", and "frequency change" — all three are scale/position
invariant, non-linear facts about the window. I compute exactly the statistics that expose them (max |z| and
second-difference spikes, best-split mean shift, median-filter residuals, 12-bin DFT magnitudes and spectral
shape), then train a tiny linear classifier on those ~40 features. This should raise dev accuracy well above
the 0.895 majority floor and above label-linear, at tens of ns/item.

What would show it does not work: dev accuracy at or below label-linear / majority, i.e. the features do not
separate the three anomaly types from clean noisy sinusoids; then the family should be dropped.
```

```python
"""label-sigfeat: hand-crafted waveform features + linear softmax, for byte-coded fixed-length windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed fixed, single thread)
Features per 64-sample window (decoded x = b*8/255-4, z-scored): 8 chunk means, 8 chunk stds, max|z|,
max/mean |1st diff|, max |2nd diff|, best-split mean shift + position, median-filter residual max/mean,
DFT magnitudes k=1..12, argmax bin, high/low spectral ratio, kurtosis.
Weights: int32 magic 0x53464531, NF, C; float32 mu[NF], sd[NF], W[NF][C], b[C]."""
import json, struct, sys
import numpy as np

SEED = 1
LR, L2, ITERS = 0.5, 1e-4, 3000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats_one(x):
    n = x.shape[0]
    mu = x.mean()
    sd = x.std() + 1e-12
    z = (x - mu) / sd
    f = []
    c = n // 8
    g = z.reshape(8, c) if n % 8 == 0 else None
    if g is not None:
        f.extend(g.mean(axis=1).tolist())
        f.extend(g.std(axis=1).tolist())
    else:  # generic equal-ish chunks
        for i in range(8):
            part = z[i * n // 8:(i + 1) * n // 8]
            f.append(part.mean()); f.append(part.std())
    f.append(np.abs(z).max())
    d1 = np.diff(z)
    d2 = np.diff(z, 2)
    f.append(np.abs(d1).max()); f.append(np.abs(d2).max())
    f.append(np.abs(d1).mean()); f.append(np.abs(d2).mean())
    cs = np.concatenate([[0.0], np.cumsum(z)])
    best, bp = 0.0, 8
    for s in range(8, n - 7):
        v = abs((cs[s] / s) - ((cs[n] - cs[s]) / (n - s)))
        if v > best:
            best, bp = v, s
    f.append(best); f.append(bp / float(n))
    med = np.empty(n)
    for i in range(n):
        lo, hi = max(0, i - 2), min(n, i + 3)
        med[i] = np.median(z[lo:hi])
    r = z - med
    f.append(np.abs(r).max()); f.append(np.abs(r).mean())
    idx = np.arange(n)
    mags = []
    for k in range(1, 13):
        re = np.sum(z * np.cos(2.0 * np.pi * k * idx / n))
        im = np.sum(z * np.sin(2.0 * np.pi * k * idx / n))
        mags.append(np.sqrt(re * re + im * im) / (n / 2.0))
    f.extend(mags)
    mags = np.array(mags)
    f.append(float(np.argmax(mags) + 1) / 12.0)
    f.append(mags[5:].sum() / (mags.sum() + 1e-12))
    m2 = np.mean(z * z); m4 = np.mean(z ** 4)
    f.append(m4 / (m2 * m2 + 1e-12) - 3.0)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    F = np.array([feats_one(X[i]) for i in range(n)], dtype=np.float64)
    NF = F.shape[1]
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Z = ((F - mu) / sd)
    W = np.zeros((NF, C), dtype=np.float64)
    b = np.zeros(C, dtype=np.float64)
    Y = np.zeros((n, C), dtype=np.float64)
    Y[np.arange(n), y] = 1.0
    for _ in range(ITERS):
        S = Z @ W + b
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(axis=0)
        W -= LR * gW
        b -= LR * gb
    out = struct.pack("<3i", 0x53464531, NF, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigfeat: ./infer weights.bin in.rec N
 * Recomputes the hand-crafted waveform features per 64-sample (any-length) byte window, standardizes with
 * stored mu/sd, and applies the linear softmax. Output: one byte per record, the argmax class (first max wins).
 * Weights: int32 magic 0x53464531, NF, C; float32 mu[NF], sd[NF], W[NF][C], b[C]. */
#include <math.h>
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
    return x < y ? -1 : x > y ? 1 : 0;
}

#define MAXD 4096
#define NF 40

static void feats(const unsigned char *xb, int n, double *f) {
    double x[MAXD], z[MAXD], med[MAXD];
    if (n > MAXD) n = MAXD;
    double mu = 0.0;
    for (int i = 0; i < n; i++) { x[i] = xb[i] * 8.0 / 255.0 - 4.0; mu += x[i]; }
    mu /= n;
    double va = 0.0;
    for (int i = 0; i < n; i++) { double e = x[i] - mu; va += e * e; }
    double sd = sqrt(va / n) + 1e-12;
    for (int i = 0; i < n; i++) z[i] = (x[i] - mu) / sd;
    int p = 0;
    for (int c = 0; c < 8; c++) {           /* chunk means */
        int lo = c * n / 8, hi = (c + 1) * n / 8;
        double s = 0.0;
        for (int i = lo; i < hi; i++) s += z[i];
        f[p++] = s / (hi - lo);
    }
    for (int c = 0; c < 8; c++) {           /* chunk stds */
        int lo = c * n / 8, hi = (c + 1) * n / 8;
        double s = 0.0, m = f[c];
        for (int i = lo; i < hi; i++) { double e = z[i] - m; s += e * e; }
        f[p++] = sqrt(s / (hi - lo));
    }
    double mx = 0.0;
    for (int i = 0; i < n; i++) if (fabs(z[i]) > mx) mx = fabs(z[i]);
    f[p++] = mx;                            /* max |z| */
    double md1 = 0.0, md2 = 0.0, ad1 = 0.0, ad2 = 0.0;
    for (int i = 0; i + 1 < n; i++) {
        double v = fabs(z[i + 1] - z[i]);
        if (v > md1) md1 = v; ad1 += v;
    }
    for (int i = 0; i + 2 < n; i++) {
        double v = fabs(z[i + 2] - 2.0 * z[i + 1] + z[i]);
        if (v > md2) md2 = v; ad2 += v;
    }
    f[p++] = md1; f[p++] = md2;
    f[p++] = ad1 / (n - 1); f[p++] = ad2 / (n - 2);
    double cs[MAXD + 1]; cs[0] = 0.0;
    for (int i = 0; i < n; i++) cs[i + 1] = cs[i] + z[i];
    double best = 0.0; int bp = 8;
    for (int s = 8; s < n - 7; s++) {
        double v = fabs(cs[s] / s - (cs[n] - cs[s]) / (n - s));
        if (v > best) { best = v; bp = s; }
    }
    f[p++] = best; f[p++] = bp / (double)n;
    for (int i = 0; i < n; i++) {           /* median filter width 5, clamped edges */
        int lo = i - 2 < 0 ? 0 : i - 2, hi = i + 3 > n ? n : i + 3;
        double w[8]; int m = 0;
        for (int j = lo; j < hi; j++) w[m++] = z[j];
        qsort(w, m, sizeof(double), cmpd);
        med[i] = (m & 1) ? w[m / 2] : 0.5 * (w[m / 2 - 1] + w[m / 2]);
    }
    double mmax = 0.0, msum = 0.0;
    for (int i = 0; i < n; i++) {
        double v = fabs(z[i] - med[i]);
        if (v > mmax) mmax = v; msum += v;
    }
    f[p++] = mmax; f[p++] = msum / n;
    double mags[12], tot = 0.0, hi = 0.0; int am = 0;
    for (int k = 1; k <= 12; k++) {
        double re = 0.0, im = 0.0;
        for (int i = 0; i < n; i++) {
            double a = 2.0 * M_PI * k * i / n;
            re += z[i] * cos(a); im += z[i] * sin(a);
        }
        mags[k - 1] = sqrt(re * re + im * im) / (n / 2.0);
        tot += mags[k - 1];
        if (k >= 6) hi += mags[k - 1];
        if (mags[k - 1] > mags[am]) am = k - 1;
    }
    for (int k = 0; k < 12; k++) f[p++] = mags[k];
    f[p++] = (am + 1) / 12.0;
    f[p++] = hi / (tot + 1e-12);
    double m2 = 0.0, m4 = 0.0;
    for (int i = 0; i < n; i++) { m2 += z[i] * z[i]; m4 += z[i] * z[i] * z[i] * z[i]; }
    m2 /= n; m4 /= n;
    f[p++] = m4 / (m2 * m2 + 1e-12) - 3.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x31 || wb[1] != 0x45 || wb[2] != 0x46 || wb[3] != 0x53) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf, C;
    memcpy(&nf, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (nf < 1 || nf > NF || C < 1 || C > 256 ||
        nw != 12L + 4L * (2L * nf + (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *sd = mu + nf;
    const float *W = sd + nf, *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF > 0 ? NF : 1], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        feats(xi, (int)k, f);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < nf; j++) s += (f[j] - mu[j]) / sd[j] * W[(long)j * C + c];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```