```hypothesis
Family: label-fourfeat — a Fourier-residual feature logistic model. Each 64-sample window is reduced to 5 physically
motivated features: (1) max normalized second difference (catches single-sample spikes, which are +-8 sd and thus
huge vs the quantized-smooth sinusoid floor), (2) half-window mean jump of the residual after removing the dominant
DFT sinusoid (catches level shifts), (3)+(4) max/SD of that residual over its robust scale (spike and broadband
energy), (5) ratio of 2nd to 1st spectral peak of a Hamming-windowed periodogram (catches injected frequency
changes, which put a second comparable peak in the spectrum). A deterministic full-batch logistic regression is
trained on z-scored features with class-balanced weights, and the decision threshold is tuned for accuracy on the
card's tuning split (last 20% of train.in) and baked into the weights file, directly optimizing the reported metric
under 10% positives. The tiny fixed feature set makes inference far cheaper per item than the table/MLP families.
It should beat label-linear, which must learn these statistics from raw bytes. If dev accuracy is <= label-linear's
(or barely above the 0.895 majority floor), the feature inductive bias does not match the generator and it fails.
```

```python
"""Fourier-residual feature logistic model for 64-sample anomaly windows (label-fourfeat).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, stdlib+numpy, single thread)
Features per window (float64, computed identically in infer.c):
  f0: max |second difference| / (1.4826*MAD of second differences)          -- spike
  f1: |mean(res[:32]) - mean(res[32:])| / (sd(x)*sqrt(2/32))                -- level shift (res = x minus
      the dominant rfft sinusoid bin 1..31 of the DC-free window)
  f2: max|res| / (1.4826*MAD(|res|))                                        -- spike (residual)
  f3: sd(res) / (1.4826*MAD(|res|))                                         -- broadband extra energy
  f4: sqrt(second spectral peak / first peak) over bins 1..31 of the
      Hamming-windowed periodogram (neighbors of the peak excluded)         -- frequency change
Class-balanced full-batch logistic regression (Adam, fixed iters, no RNG). Decision threshold chosen to maximize
accuracy on the tuning split (last 20% of train.in, file order); model trained on all of train.
weights.bin: int32 magic 0x31524646, int32 nf, float64 mu[nf], sd[nf], w[nf], b, tau."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x31524646
ITERS, LR, L2 = 4000, 0.1, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = x.shape[0]
    f = np.empty((n, 5), dtype=np.float64)
    d2 = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]
    med = np.median(d2, axis=1, keepdims=True)
    s1 = 1.4826 * np.median(np.abs(d2 - med), axis=1) + 1e-9
    f[:, 0] = np.abs(d2).max(axis=1) / s1
    xc = x - x.mean(axis=1, keepdims=True)
    R = np.fft.rfft(xc, axis=1)
    k1 = 1 + np.argmax(np.abs(R[:, 1:32]), axis=1)
    i = np.arange(64)
    r = xc.copy()
    for row in range(n):
        k = int(k1[row])
        if k == 32:
            r[row] -= R[row, 32].real * np.cos(np.pi * i) / 64.0
        else:
            ang = 2.0 * np.pi * k * i / 64.0
            r[row] -= 2.0 * (R[row, k].real * np.cos(ang) - R[row, k].imag * np.sin(ang)) / 64.0
    sdx = x.std(axis=1) + 1e-9
    f[:, 1] = np.abs(r[:, :32].mean(axis=1) - r[:, 32:].mean(axis=1)) / (sdx * math.sqrt(2.0 / 32.0))
    ar = np.abs(r)
    s2 = 1.4826 * np.median(ar, axis=1) + 1e-9
    f[:, 2] = ar.max(axis=1) / s2
    f[:, 3] = r.std(axis=1) / s2
    ham = 0.54 - 0.46 * np.cos(2.0 * np.pi * i / 63.0)
    Rw = np.fft.rfft(x * ham, axis=1)
    P = np.abs(Rw[:, 1:32]) ** 2
    kp = P.argmax(axis=1)
    p1 = P[np.arange(n), kp]
    Pm = P.copy()
    for row in range(n):
        for kk in (kp[row] - 1, kp[row], kp[row] + 1):
            if 0 <= kk < 31:
                Pm[row, kk] = 0.0
    f[:, 4] = np.sqrt(Pm.max(axis=1) / np.maximum(p1, 1e-30))
    return f


def fit_logistic(z, y):
    n = len(y)
    npos, nneg = int(y.sum()), n - int(y.sum())
    sw = np.where(y == 1, n / (2.0 * max(npos, 1)), n / (2.0 * max(nneg, 1)))
    sw = sw / sw.sum()
    nf = z.shape[1]
    w = np.zeros(nf)
    b = 0.0
    mw = np.zeros(nf); vw = np.zeros(nf); mb = 0.0; vb = 0.0
    for t in range(1, ITERS + 1):
        s = z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) * sw
        gw = z.T @ g + L2 * w
        gb = g.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        cw = math.sqrt(1.0 - 0.999 ** t); cb = math.sqrt(1.0 - 0.999 ** t)
        w -= LR * (mw / cw) / (np.sqrt(vw / cw) + 1e-8)
        b -= LR * (mb / cb) / (math.sqrt(vb / cb) + 1e-8)
    return w, b


def best_threshold(s, y):
    cands = []
    ss = np.sort(np.unique(s))
    cands.append(ss[0] - 1.0)
    for a, b2 in zip(ss[:-1], ss[1:]):
        cands.append(0.5 * (a + b2))
    cands.append(ss[-1] + 1.0)
    best_tau, best_acc = cands[0], -1.0
    for tau in cands:  # ascending order, so strict > keeps the smallest tau on ties
        acc = ((s > tau).astype(np.int64) == y).mean()
        if acc > best_acc:
            best_acc, best_tau = acc, tau
    return best_tau


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = features(X)
    mu = F.mean(axis=0)
    sd = F.std(axis=0) + 1e-12
    Z = (F - mu) / sd
    w, b = fit_logistic(Z, y)
    s = Z @ w + b
    n = len(y)
    tau = best_threshold(s[int(0.8 * n):], y[int(0.8 * n):])  # tuning split only
    nf = F.shape[1]
    out = struct.pack("<ii", MAGIC, nf)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += w.astype("<f8").tobytes() + struct.pack("<dd", b, tau)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Fourier-residual feature logistic model: ./infer weights.bin in.rec N
 * Reads N records of d bytes each, computes the 5 features of train.py in double precision,
 * applies the stored z-scores and logistic weights, thresholded at tau. Output: one byte per
 * record (0/1). Weights format: int32 magic 0x31524646, int32 nf, float64 mu[nf], sd[nf], w[nf], b, tau. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXF 64

static double CT[33][64], ST[33][64];

static void init_tables(void) {
    for (int k = 0; k <= 32; k++)
        for (int i = 0; i < 64; i++) {
            double a = 2.0 * M_PI * (double)k * (double)i / 64.0;
            CT[k][i] = cos(a);
            ST[k][i] = sin(a);
        }
}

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
    return (x > y) - (x < y);
}

static double median(double *v, int n) { /* n even; averages the two middle values like numpy */
    qsort(v, n, sizeof(double), cmp_d);
    return 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    init_tables();
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != 0x31524646 || nf < 1 || nf > MAXF || nw != 16 + 24L * nf) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 8);
    const double *sd = mu + nf;
    const double *W = sd + nf;
    double bias, tau;
    memcpy(&bias, (const unsigned char *)(W + nf), 8);
    memcpy(&tau, (const unsigned char *)(W + nf) + 8, 8);
    for (int j = 0; j < nf; j++) if (!(sd[j] > 0.0)) { fprintf(stderr, "bad scale\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char rec[1];
    for (long item = 0; item < N; item++) {
        uint32_t k;
        const unsigned char *xb = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", item, k); return 3; }
        double x[64], xc[64], r[64], d2[62], buf[64], xw[64];
        double mean = 0.0;
        for (int i = 0; i < 64; i++) { x[i] = (double)xb[i] * (8.0 / 255.0) - 4.0; mean += x[i]; }
        mean /= 64.0;
        double m2 = 0.0;
        for (int i = 0; i < 64; i++) { xc[i] = x[i] - mean; m2 += xc[i] * xc[i]; }
        double sdx = sqrt(m2 / 64.0) + 1e-9;
        for (int i = 0; i < 62; i++) d2[i] = xc[i + 2] - 2.0 * xc[i + 1] + xc[i];
        memcpy(buf, d2, sizeof d2);
        double med = median(buf, 62);
        for (int i = 0; i < 62; i++) buf[i] = fabs(d2[i] - med);
        double s1 = 1.4826 * median(buf, 62) + 1e-9;
        double mx = 0.0;
        for (int i = 0; i < 62; i++) if (fabs(d2[i]) > mx) mx = fabs(d2[i]);
        double f[MAXF];
        f[0] = mx / s1;
        /* dominant sinusoid (bins 1..31) removal on the DC-free window */
        double best = -1.0; int k1 = 1;
        double Rr[33], Ri[33];
        for (int kk = 1; kk <= 31; kk++) {
            double re = 0.0, im = 0.0;
            for (int i = 0; i < 64; i++) { re += xc[i] * CT[kk][i]; im -= xc[i] * ST[kk][i]; }
            Rr[kk] = re; Ri[kk] = im;
            double a = re * re + im * im;
            if (a > best) { best = a; k1 = kk; }
        }
        for (int i = 0; i < 64; i++)
            r[i] = xc[i] - 2.0 * (Rr[k1] * CT[k1][i] - Ri[k1] * ST[k1][i]) / 64.0;
        double mh1 = 0.0, mh2 = 0.0, mr2 = 0.0;
        for (int i = 0; i < 32; i++) { mh1 += r[i]; mh2 += r[i + 32]; }
        for (int i = 0; i < 64; i++) mr2 += r[i] * r[i];
        f[1] = fabs(mh1 - mh2) / 32.0 / (sdx * sqrt(2.0 / 32.0));
        for (int i = 0; i < 64; i++) buf[i] = fabs(r[i]);
        double s2 = 1.4826 * median(buf, 64) + 1e-9;
        mx = 0.0;
        for (int i = 0; i < 64; i++) if (buf[i] > mx) mx = buf[i];
        f[2] = mx / s2;
        f[3] = sqrt(mr2 / 64.0) / s2;
        /* Hamming-windowed periodogram peak ratio, bins 1..31 */
        for (int i = 0; i < 64; i++) xw[i] = x[i] * (0.54 - 0.46 * CT[16][i] * 0.0 + 0.0); /* placeholder */
        for (int i = 0; i < 64; i++) xw[i] = x[i] * (0.54 - 0.46 * cos(2.0 * M_PI * (double)i / 63.0));
        double p[31];
        best = -1.0; int kp = 0;
        for (int kk = 1; kk <= 31; kk++) {
            double re = 0.0, im = 0.0;
            for (int i = 0; i < 64; i++) { re += xw[i] * CT[kk][i]; im -= xw[i] * ST[kk][i]; }
            p[kk - 1] = re * re + im * im;
            if (p[kk - 1] > best) { best = p[kk - 1]; kp = kk - 1; }
        }
        double p1 = p[kp];
        p[kp] = 0.0;
        if (kp - 1 >= 0) p[kp - 1] = 0.0;
        if (kp + 1 < 31) p[kp + 1] = 0.0;
        double p2 = 0.0;
        for (int kk = 0; kk < 31; kk++) if (p[kk] > p2) p2 = p[kk];
        f[4] = sqrt(p2 / (p1 > 1e-30 ? p1 : 1e-30));
        double s = bias;
        for (int j = 0; j < nf; j++) s += W[j] * ((f[j] - mu[j]) / sd[j]);
        rec[0] = (s > tau) ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(rec, 1, 1, stdout);
    }
    return 0;
}
```