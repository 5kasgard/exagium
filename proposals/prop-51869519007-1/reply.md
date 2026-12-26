```hypothesis
Family: label-afeat — handcrafted time-series anomaly features (point statistics, first/second
differences, residual-from-moving-average, split-level-shift scan, half-window frequency-energy
ratio) feeding a class-weighted logistic regression. The three injected anomaly types (spike,
level shift, frequency change) are each directly captured by one of these nonlinear transforms
(max |residual|, max split mean-gap, log ratio of second-difference energy between halves),
which a linear model on raw quantized bytes cannot express well. Failure mode: if dev accuracy
is below label-linear's, or reproduce gives non-identical weights, the family does not work.
```
```python
"""label-afeat: handcrafted anomaly features + class-weighted logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features (computed identically in infer.c, float64): mean, std, max/2nd-max |dev|, diff1 std/max,
count |diff1|>3sd, diff2 max/std, moving-average residual max/std/count>3sd/residual argmax,
max split mean-gap, half-window std log-ratio, half-window diff2-energy log-ratio, max |v|,
max-|dev| position. Weights: int32 magic 0x41465231, int32 nf, float32 w[nf], float32 bias."""
import json, math, struct, sys

import numpy as np

SEED, ITERS, LR, L2, POSW = 1, 4000, 0.05, 1e-3, 9.0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def mean(a):
    return float(np.sum(a) / len(a))


def pstd(a):
    m = mean(a)
    return math.sqrt(float(np.sum((a - m) ** 2)) / len(a))


def features(v):
    f = []
    n = len(v)
    m = mean(v)
    f.append(m)
    sd = pstd(v)
    f.append(sd)
    dev = np.abs(v - m)
    order = np.sort(dev)[::-1]
    f.append(order[0])
    f.append(order[1])
    d1 = v[1:] - v[:-1]
    s1 = pstd(d1)
    f.append(s1)
    f.append(np.max(np.abs(d1)))
    f.append(float(np.sum(np.abs(d1) > 3.0 * s1)))
    d2 = v[2:] - 2.0 * v[1:-1] + v[:-2]
    f.append(np.max(np.abs(d2)))
    f.append(pstd(d2))
    res = np.empty(n)
    for i in range(n):
        lo, hi = max(0, i - 2), min(n, i + 3)
        res[i] = v[i] - float(np.sum(v[lo:hi]) / (hi - lo))
    rsd = pstd(res)
    f.append(np.max(np.abs(res)))
    f.append(rsd)
    f.append(float(np.sum(np.abs(res) > 3.0 * rsd)))
    f.append(float(np.argmax(np.abs(res))) / n)
    best = 0.0
    for i in range(8, n - 7):
        d = abs(float(np.sum(v[:i]) / i) - float(np.sum(v[i:]) / (n - i)))
        if d > best:
            best = d
    f.append(best)
    a, b = v[:n // 2], v[n // 2:]
    f.append(math.log((pstd(b) + 1e-12) / (pstd(a) + 1e-12)))
    e2a = float(np.mean(d2[:len(d2) // 2] ** 2))
    e2b = float(np.mean(d2[len(d2) // 2:] ** 2))
    f.append(math.log((e2b + 1e-12) / (e2a + 1e-12)))
    f.append(np.max(np.abs(v)))
    f.append(float(np.argmax(dev)) / n)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    V = (X.astype(np.float64) * 8.0 / 255.0) - 4.0
    F = np.array([features(V[i]) for i in range(len(V))])
    mu, sg = F.mean(0), F.std(0)
    sg[sg == 0] = 1.0
    Z = (F - mu) / sg
    n, nf = Z.shape
    w = np.zeros(nf)
    b = 0.0
    mw = np.zeros(nf); vw = np.zeros(nf)
    sw = np.zeros(nf); vw2 = 0.0
    swb = 0.0
    sw2 = np.zeros(nf)
    yy = y.astype(np.float64)
    cw = np.where(yy > 0.5, POSW, 1.0)
    swsum = float(cw.sum())
    for t in range(1, ITERS + 1):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - yy) * cw
        gw = (Z.T @ g) / swsum + L2 * w
        gb = float(g.sum()) / swsum
        mw = 0.9 * mw + 0.1 * gw
        vw = 0.999 * vw + 0.001 * gw * gw
        swb = 0.9 * swb + 0.1 * gb
        vw2 = 0.999 * vw2 + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (swb / (1 - 0.9 ** t)) / (math.sqrt(vw2 / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<2i", 0x41465231, nf)
    out += np.concatenate([w, [b]]).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-afeat infer: ./infer weights.bin in.rec N  (output: one byte, 0 or 1 per record) */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read\n"); exit(3); }
    fclose(f);
    return b;
}

static double mean_of(const double *a, int n) { double s = 0; for (int i = 0; i < n; i++) s += a[i]; return s / n; }
static double pstd(const double *a, int n) { double m = mean_of(a, n), s = 0; for (int i = 0; i < n; i++) s += (a[i]-m)*(a[i]-m); return sqrt(s / n); }

static int cmpd(const void *x, const void *y) { double a = *(const double*)x, b = *(const double*)y; return a < b ? -1 : a > b ? 1 : 0; }

static void features(const double *v, double *f) {
    int n = D, k = 0;
    double m = mean_of(v, n);
    f[k++] = m;
    double sd = pstd(v, n);
    f[k++] = sd;
    double dev[D]; for (int i = 0; i < n; i++) dev[i] = fabs(v[i] - m);
    double srt[D]; memcpy(srt, dev, sizeof dev);
    qsort(srt, n, sizeof(double), cmpd);
    f[k++] = srt[n-1];
    f[k++] = srt[n-2];
    double d1[D-1], s1;
    for (int i = 0; i < n-1; i++) d1[i] = v[i+1] - v[i];
    s1 = pstd(d1, n-1);
    f[k++] = s1;
    double mx = 0; for (int i = 0; i < n-1; i++) if (fabs(d1[i]) > mx) mx = fabs(d1[i]);
    f[k++] = mx;
    int c = 0; for (int i = 0; i < n-1; i++) if (fabs(d1[i]) > 3.0*s1) c++;
    f[k++] = (double)c;
    double d2[D-2];
    for (int i = 0; i < n-2; i++) d2[i] = v[i+2] - 2.0*v[i+1] + v[i];
    mx = 0; for (int i = 0; i < n-2; i++) if (fabs(d2[i]) > mx) mx = fabs(d2[i]);
    f[k++] = mx;
    f[k++] = pstd(d2, n-2);
    double res[D];
    for (int i = 0; i < n; i++) {
        int lo = i-2 < 0 ? 0 : i-2, hi = i+3 > n ? n : i+3, cnt = hi-lo;
        res[i] = v[i] - mean_of(v+lo, cnt);
    }
    double rsd = pstd(res, n);
    mx = 0; for (int i = 0; i < n; i++) if (fabs(res[i]) > mx) mx = fabs(res[i]);
    f[k++] = mx;
    f[k++] = rsd;
    c = 0; for (int i = 0; i < n; i++) if (fabs(res[i]) > 3.0*rsd) c++;
    f[k++] = (double)c;
    int am = 0; for (int i = 1; i < n; i++) if (fabs(res[i]) > fabs(res[am])) am = i;
    f[k++] = (double)am / n;
    double best = 0;
    for (int i = 8; i < n-7; i++) {
        double d = fabs(mean_of(v, i) - mean_of(v+i, n-i));
        if (d > best) best = d;
    }
    f[k++] = best;
    double la = pstd(v, n/2), lb = pstd(v+n/2, n/2);
    f[k++] = log((lb + 1e-12) / (la + 1e-12));
    int h = (n-2)/2, ha = 0, hb = 0;
    for (int i = 0; i < h; i++) ha += d2[i]*d2[i];
    for (int i = h; i < n-2; i++) hb += d2[i]*d2[i];
    double ea = (double)ha / h, eb = (double)hb / (n-2-h);
    f[k++] = log((eb + 1e-12) / (ea + 1e-12));
    mx = 0; for (int i = 0; i < n; i++) if (fabs(v[i]) > mx) mx = fabs(v[i]);
    f[k++] = mx;
    am = 0; for (int i = 1; i < n; i++) if (dev[i] > dev[am]) am = i;
    f[k++] = (double)am / n;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x31 || wb[1] != 0x52 || wb[2] != 0x46 || wb[3] != 0x41) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nf;
    memcpy(&nf, wb + 4, 4);
    if (nf < 1 || nf > 4096 || nw != 8L + 4L * (nf + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *wbv = (float *)(wb + 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[D], f[32];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t kk = x[pos] | x[pos+1] << 8 | x[pos+2] << 16 | (uint32_t)x[pos+3] << 24;
        if (pos + 4 + (long)kk > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int)kk != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, kk, D); return 3; }
        pos += 4;
        for (int j = 0; j < D; j++) v[j] = x[pos + j] * 8.0 / 255.0 - 4.0;
        pos += D;
        features(v, f);
        double s = wbv[nf];
        for (int j = 0; j < nf; j++) s += (double)wbv[j] * f[j];
        unsigned char out = s > 0.0 ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```