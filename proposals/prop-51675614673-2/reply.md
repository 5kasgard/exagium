```hypothesis
Family: label-resid — a feature-based detector, not a per-byte table model. Instead of raw byte
values, each 64-sample window is reduced to 11 interpretable statistics chosen for the three
injected anomaly types (spike, level shift, frequency change): deviation from the window median
(max, top-4 mean), max |2nd difference|, max deviation from the neighbour average, max deviation
from a moving-median-5, |mean(first half) - mean(second half)|, mean/range of first differences,
MAD-outlier fraction, std, range. A weighted logistic regression (positive class weight and
decision threshold tuned on the card's tuning split = last 20% of train.in only, then retrained on
all of train) separates normal from anomalous windows. Sinusoid normals are smooth and symmetric,
so their residuals are small and stable, while all three injections leave large residuals; a linear
boundary on these features should beat a raw-byte linear model that must spend capacity learning
the sinusoid shape. Falsification: if tuning-split accuracy of this feature model does not exceed
the same split's accuracy of a raw-byte logistic baseline (or dev accuracy <= label-linear), the
family does not help.
```

```python
"""label-resid: residual/shape-feature logistic detector for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: fixed seeds, single thread)
Features per window (float64): max|x-median|, mean of top-4 |x-median|, max |2nd difference|,
max |x - neighbour avg|, max |x - moving-median-5|, |mean(h1)-mean(h2)|, mean|d1|, range(d1),
fraction |x-median| > 3*1.4826*MAD, std, range. Weighted logistic regression (full-batch Adam);
positive weight pw and probability threshold tuned on the tuning split (last 20% of train.in, file
order), then retrained on all of train. weights.bin: int32 magic 0x31534552, d, F; float32 mu[F],
sd[F], w[F], b, t (logit threshold)."""
import json, struct, sys
import numpy as np

SEED, STEPS, LR, L2 = 0, 2000, 0.05, 1e-4
PWS = [1.0, 2.0, 4.0, 9.0, 16.0]
D, F = 64, 11


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    med = np.median(X, axis=1, keepdims=True)
    a = np.abs(X - med)
    asort = np.sort(a, axis=1)
    f0 = a.max(1)
    f1 = asort[:, -4:].mean(1)
    d2 = X[:, 2:] - 2.0 * X[:, 1:-1] + X[:, :-2]
    f2 = np.abs(d2).max(1)
    nb = X[:, 1:-1] - (X[:, :-2] + X[:, 2:]) / 2.0
    f3 = np.abs(nb).max(1)
    med5 = np.empty_like(X)
    for j in range(D):
        lo, hi = max(j - 2, 0), min(j + 2, D - 1)
        med5[:, j] = np.median(X[:, lo:hi + 1], axis=1)
    f4 = np.abs(X - med5).max(1)
    f5 = np.abs(X[:, :32].mean(1) - X[:, 32:].mean(1))
    d1 = np.diff(X, axis=1)
    f6 = np.abs(d1).mean(1)
    f7 = d1.max(1) - d1.min(1)
    mad = np.median(a, axis=1)
    f8 = (a > (3.0 * 1.4826 * mad)[:, None]).mean(1)
    f9 = X.std(1)
    f10 = X.max(1) - X.min(1)
    return np.stack([f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10], axis=1)


def fitw(Xs, y, pw):
    n = len(y)
    sw = np.where(y == 1, pw, 1.0)
    w = np.zeros(F)
    b = 0.0
    mw = np.zeros(F); vw = np.zeros(F); mb = 0.0; vb = 0.0
    for t in range(1, STEPS + 1):
        p = 1.0 / (1.0 + np.exp(-(Xs @ w + b)))
        g = sw * (p - y)
        gw = Xs.T @ g / n + L2 * w
        gb = g.mean()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return w, b


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Fs = feats(X)
    n = len(y)
    cut = n - n // 5                      # tuning split: last 20%, file order
    itr, itn = np.arange(cut), np.arange(cut, n)
    ps = np.arange(0.05, 0.951, 0.025)
    logits = np.log(ps / (1.0 - ps))
    mu_t, sd_t = Fs[itr].mean(0), Fs[itr].std(0); sd_t[sd_t == 0] = 1.0
    A = (Fs[itr] - mu_t) / sd_t
    B = (Fs[itn] - mu_t) / sd_t
    best = None
    for pw in PWS:
        w, b = fitw(A, y[itr], pw)
        sc = B @ w + b
        for lg in logits:
            acc = ((sc > lg).astype(np.int64) == y[itn]).mean()
            key = (-acc, pw, abs(lg))
            if best is None or key < best[0]:
                best = (key, pw, lg)
    _, pw, thr = best
    mu, sd = Fs.mean(0), Fs.std(0); sd[sd == 0] = 1.0
    Z = (Fs - mu) / sd
    w, b = fitw(Z, y, pw)
    out = struct.pack("<3i", 0x31534552, D, F)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<2f", b, float(thr))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N
 * Recomputes the 11 window features in double, z-scores with stored mu/sd, scores with stored
 * logistic weights, outputs 1 if score > logit-threshold else 0. Weights file: 12-byte header
 * (magic 0x31534552, d, F) then float32 mu[F], sd[F], w[F], b, t. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

static double median_of(double *v, int n) { /* v is modified; caller passes a scratch copy */
    qsort(v, (size_t)n, sizeof(double), cmp_d);
    return (n & 1) ? v[n / 2] : (v[n / 2 - 1] + v[n / 2]) / 2.0;
}

static void feats(const unsigned char *xb, double *f) {
    double x[64], a[64], as[64], tmp[8], med5[64];
    for (int j = 0; j < 64; j++) x[j] = (double)xb[j];
    double s[64];
    memcpy(s, x, sizeof s);
    double med = median_of(s, 64);
    double dmax = -1.0 / 0.0, dmin = 1.0 / 0.0, amax = -1.0 / 0.0, amin = 1.0 / 0.0;
    for (int j = 0; j < 64; j++) {
        a[j] = fabs(x[j] - med);
        if (x[j] > dmax) dmax = x[j];
        if (x[j] < amin) amin = x[j];
    }
    f[0] = 0.0;
    for (int j = 0; j < 64; j++) if (a[j] > f[0]) f[0] = a[j];
    memcpy(as, a, sizeof a);
    qsort(as, 64, sizeof(double), cmp_d);
    f[1] = (as[60] + as[61] + as[62] + as[63]) / 4.0;
    double mx = 0.0;
    for (int j = 1; j <= 62; j++) {
        double v = fabs(x[j + 1] - 2.0 * x[j] + x[j - 1]);
        if (v > mx) mx = v;
    }
    f[2] = mx;
    mx = 0.0;
    for (int j = 1; j <= 62; j++) {
        double v = fabs(x[j] - (x[j - 1] + x[j + 1]) / 2.0);
        if (v > mx) mx = v;
    }
    f[3] = mx;
    for (int j = 0; j < 64; j++) {
        int lo = j - 2 < 0 ? 0 : j - 2, hi = j + 2 > 63 ? 63 : j + 2, n = hi - lo + 1;
        for (int t = 0; t < n; t++) tmp[t] = x[lo + t];
        med5[j] = median_of(tmp, n);
    }
    mx = 0.0;
    for (int j = 0; j < 64; j++) {
        double v = fabs(x[j] - med5[j]);
        if (v > mx) mx = v;
    }
    f[4] = mx;
    double m1 = 0.0, m2 = 0.0;
    for (int j = 0; j < 32; j++) m1 += x[j];
    for (int j = 32; j < 64; j++) m2 += x[j];
    f[5] = fabs(m1 / 32.0 - m2 / 32.0);
    double ds = 0.0;
    mx = -1.0 / 0.0; double mn = 1.0 / 0.0;
    for (int j = 0; j < 63; j++) {
        double d = x[j + 1] - x[j];
        ds += fabs(d);
        if (d > mx) mx = d;
        if (d < mn) mn = d;
    }
    f[6] = ds / 63.0;
    f[7] = mx - mn;
    memcpy(as, a, sizeof a);
    qsort(as, 64, sizeof(double), cmp_d);
    double mad = (as[31] + as[32]) / 2.0;
    double thr = 3.0 * 1.4826 * mad;
    long cnt = 0;
    for (int j = 0; j < 64; j++) if (a[j] > thr) cnt++;
    f[8] = (double)cnt / 64.0;
    double mu = 0.0;
    for (int j = 0; j < 64; j++) mu += x[j];
    mu /= 64.0;
    double vs = 0.0;
    for (int j = 0; j < 64; j++) vs += (x[j] - mu) * (x[j] - mu);
    f[9] = sqrt(vs / 64.0);
    f[10] = dmax - amin;
}

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? (size_t)*n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
    if (fread(b, 1, (size_t)*n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, F;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4);
    if (magic != 0x31534552 || d != 64 || F != 11 ||
        nw != 12 + 4L * (3L * F + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12), *sd = mu + F, *w = sd + F;
    float b, t;
    memcpy(&b, w + F, 4); memcpy(&t, w + F + 1, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double f[11], sc = (double)b;
        feats(xi, f);
        for (int j = 0; j < F; j++) sc += (double)w[j] * ((f[j] - (double)mu[j]) / (double)sd[j]);
        unsigned char out = sc > (double)t ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    free(wb); free(x);
    return 0;
}
```