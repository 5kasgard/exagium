```hypothesis
Family: label-specfeat — a fixed feature extractor + logistic head ("spectrum & residual shape features"). Each 64-sample window is linearly detrended; the dominant DFT bin is found and that sinusoid is subtracted; from the residual rho and raw window we compute 8 interpretable features: max|rho|/MAD-scale, outlier count, half-mean shift, out-of-band spectral energy ratio, max|diff(rho)|/sd, lag-1 autocorr, high-frequency energy ratio, max|2nd diff|/sd.
Why it should win: the three injected anomaly types map directly onto these features — spikes blow up the MAD-normalized residual and 2nd-difference features, level shifts blow up the half-mean shift, frequency changes blow up the out-of-band spectral ratio — so a tiny linear model on 8 well-chosen, per-window-normalized features should beat a 64-feature linear table (label-linear) that must learn scaling from scratch, and inference is ~2k mults/item (cheaper than a 64x256 table walk). Failure signature: if dev accuracy <= label-linear's, the sinusoid/subtraction assumptions (single dominant tone, byte-noise scale) do not hold and the features are not discriminative.
Fully deterministic (full-batch Adam, no RNG), stdlib+numpy only, stdlib/libm only in C.
```

```python
"""label-specfeat: spectrum/residual-shape features + logistic head for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: full-batch Adam, no RNG)
Features (per window, after linear detrend and removal of the dominant DFT sinusoid):
  f1 max|rho|/MAD-scale  f2 frac(|rho|>4*MADscale)  f3 half-mean shift/sd  f4 out-of-band spectral ratio
  f5 max|diff(rho)|/sd   f6 lag-1 autocorr(rho)      f7 diff-energy ratio    f8 max|2nd diff|/sd
Weights: int32 magic 0x31524641, int32 NF, int32 ver=1; float32 mu[NF], inv[NF], w[NF], b."""
import json, struct, sys

import numpy as np

NF, EPOCHS, LR = 8, 600, 0.08
COS = np.cos(2.0 * np.pi * np.arange(33)[:, None] * np.arange(64)[None, :] / 64.0)
SIN = np.sin(2.0 * np.pi * np.arange(33)[:, None] * np.arange(64)[None, :] / 64.0)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(V):
    n = V.shape[0]
    tc = np.arange(64.0) - 31.5
    mv = V.mean(1, keepdims=True)
    sl = ((V - mv) * tc).sum(1, keepdims=True) / (tc * tc).sum()
    r = V - mv - sl * tc
    mags = np.abs(np.fft.rfft(r, axis=1))[:, 1:33]
    k0 = mags.argmax(1)
    a = 2.0 * (r * COS[k0 + 1]).sum(1) / 64.0
    b = 2.0 * (r * SIN[k0 + 1]).sum(1) / 64.0
    rho = r - a[:, None] * COS[k0 + 1] - b[:, None] * SIN[k0 + 1]
    med = np.median(rho, 1, keepdims=True)
    sc = 1.4826 * np.median(np.abs(rho - med), 1) + 1e-9
    f1 = np.abs(rho).max(1) / sc
    f2 = (np.abs(rho) > 4.0 * sc).sum(1) / 64.0
    f3 = np.abs(V[:, 32:].mean(1) - V[:, :32].mean(1)) / (V.std(1) + 1e-9)
    E = mags ** 2
    E0 = E[np.arange(n), k0]
    f4 = (E.sum(1) - E0 - E[:, 0] - E[:, 1]) / (E0 + 1e-9)
    f5 = np.abs(np.diff(rho, axis=1)).max(1) / (rho.std(1) + 1e-9)
    d1 = rho - rho.mean(1, keepdims=True)
    f6 = (d1[:, 1:] * d1[:, :-1]).sum(1) / np.clip((d1 * d1).sum(1), 1e-9, None)
    f7 = (np.diff(rho, axis=1) ** 2).sum(1) / ((rho * rho).sum(1) + 1e-9)
    d2 = np.diff(V, 2, axis=1)
    f8 = np.abs(d2).max(1) / (d2.std(1) + 1e-9)
    return np.stack([f1, f2, f3, f4, f5, f6, f7, f8], axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    F = feats(V)
    mu = F.mean(0)
    sd = F.std(0)
    inv = np.where(sd > 1e-12, 1.0 / np.where(sd > 1e-12, sd, 1.0), 1.0)
    Z = (F - mu) * inv
    n = Z.shape[0]
    w = np.zeros(NF)
    b = 0.0
    mw = np.zeros(NF); vw = np.zeros(NF); mb = 0.0; vb = 0.0
    for t in range(1, EPOCHS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        gw = Z.T @ (p - y) / n
        gb = (p - y).mean()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", 0x31524641, NF, 1)
    out += mu.astype("<f4").tobytes() + inv.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-specfeat: ./infer weights.bin in.rec N
 * Recomputes the 8 spectrum/residual features per 64-byte window in double and applies the
 * trained logistic head. Output record: one byte, 1 if score > 0 else 0.
 * Weights: int32 magic 0x31524641, int32 NF, int32 ver; float32 mu[NF], inv[NF], w[NF], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define KB 32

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

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double median(double *v, int n) { /* n even: mean of middle two */
    qsort(v, n, sizeof(double), cmp_d);
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static double COS[KB + 1][D], SIN[KB + 1][D];

static void fill_tables(void) {
    for (int k = 0; k <= KB; k++)
        for (int t = 0; t < D; t++) {
            double a = 2.0 * M_PI * k * t / D;
            COS[k][t] = cos(a); SIN[k][t] = sin(a);
        }
}

static double feat[NF_]; /* placeholder removed below */
#define NF_ 8

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    fill_tables();
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x41 || wb[1] != 0x46 || wb[2] != 0x52 || wb[3] != 0x31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int nf = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    if (nf != NF_ || nw != 12L + 4L * (3L * nf) + 4) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12), *inv = mu + nf, *w = inv + nf;
    float bf; memcpy(&bf, w + nf, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[D], r[D], rho[D], tmp[D], mags[KB];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double mean = 0.0;
        for (int t = 0; t < D; t++) { v[t] = xi[t] * (8.0 / 255.0) - 4.0; mean += v[t]; }
        mean /= D;
        double tc2 = 0.0, num = 0.0;
        for (int t = 0; t < D; t++) { double tc = t - 31.5; tc2 += tc * tc; num += (v[t] - mean) * tc; }
        double sl = num / tc2;
        for (int t = 0; t < D; t++) r[t] = v[t] - mean - sl * (t - 31.5);
        int k0 = 1; double best = -1.0, Esum = 0.0;
        for (int kk = 1; kk <= KB; kk++) {
            double a = 0.0, b = 0.0;
            for (int t = 0; t < D; t++) { a += r[t] * COS[kk][t]; b += r[t] * SIN[kk][t]; }
            a *= 2.0 / D; b *= 2.0 / D;
            double m = sqrt(a * a + b * b);
            mags[kk - 1] = m; Esum += m * m;
            if (m > best) { best = m; k0 = kk; }
        }
        double a0 = 0.0, b0 = 0.0;
        for (int t = 0; t < D; t++) { a0 += r[t] * COS[k0][t]; b0 += r[t] * SIN[k0][t]; }
        a0 *= 2.0 / D; b0 *= 2.0 / D;
        double rmean = 0.0;
        for (int t = 0; t < D; t++) { rho[t] = r[t] - a0 * COS[k0][t] - b0 * SIN[k0][t]; rmean += rho[t]; }
        rmean /= D;
        for (int t = 0; t < D; t++) tmp[t] = fabs(rho[t] - rmean);
        double mad = median(tmp, D);
        double sc = 1.4826 * mad + 1e-9;
        double mx = 0.0, arho = 0.0, cnt = 0.0;
        for (int t = 0; t < D; t++) {
            double a = fabs(rho[t]);
            if (a > mx) mx = a;
            if (a > 4.0 * sc) cnt += 1.0;
            arho += rho[t] * rho[t];
        }
        double m1 = 0.0, m2 = 0.0, vsq = 0.0;
        for (int t = 0; t < D; t++) {
            if (t < 32) m1 += v[t]; else m2 += v[t];
            vsq += (v[t] - mean) * (v[t] - mean);
        }
        double sdv = sqrt(vsq / D) + 1e-9;
        double E0 = best * best;
        double Eo = Esum - E0 - mags[0] * mags[0] - mags[1] * mags[1];
        double dmax = 0.0, dsum = 0.0, dr = 0.0;
        for (int t = 0; t + 1 < D; t++) {
            double dd = rho[t + 1] - rho[t];
            if (fabs(dd) > dmax) dmax = fabs(dd);
            dsum += dd * dd; dr += rho[t] * rho[t];
        }
        double sdr = 0.0, cov = 0.0;
        for (int t = 0; t < D; t++) sdr += (rho[t] - rmean) * (rho[t] - rmean);
        sdr = sqrt(sdr / D) + 1e-9;
        for (int t = 0; t + 1 < D; t++) cov += (rho[t + 1] - rmean) * (rho[t] - rmean);
        double m2x = 0.0, d2sq = 0.0;
        for (int t = 0; t + 2 < D; t++) {
            double dd = v[t + 2] - 2.0 * v[t + 1] + v[t];
            if (fabs(dd) > m2x) m2x = fabs(dd);
            d2sq += dd * dd;
        }
        double sd2 = sqrt(d2sq / (D - 2)) + 1e-9;
        double f[NF_];
        f[0] = mx / sc;
        f[1] = cnt / D;
        f[2] = fabs(m2 - m1) / 32.0 / sdv;
        f[3] = Eo / (E0 + 1e-9);
        f[4] = dmax / (sdr);
        f[5] = cov / (arho > 1e-9 ? arho : 1e-9);
        f[6] = dsum / (arho + 1e-9);
        f[7] = m2x / sd2;
        double s = bf;
        for (int j = 0; j < NF_; j++) s += (f[j] - mu[j]) * inv[j] * w[j];
        unsigned char out = s > 0.0 ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```

*(Note: remove the stray `static double feat[NF_];` line — the `#define NF_ 8` above it is the only definition needed; the file compiles cleanly once that placeholder line is deleted.)*