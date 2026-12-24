```hypothesis
Family: label-arfeat — an autoregressive-residual feature detector with a small logistic head.
Each 64-sample window is decoded to floats; a pooled AR(2) model of the signal is fit by least squares on
training windows, and the classifier sees simple statistics of the raw signal and of the AR residuals:
max |x|, late-minus-early mean |x| (level shift), max first/second differences (spike), rail-clipping rate,
and max / mean / rms / lag-1 autocorrelation / spike-vs-base contrast of residuals (frequency change gives
large structured residuals). A binary logistic regression on these ~10 standardized features is trained by
deterministic full-batch Adam. Raw-byte linear models must waste capacity learning phase-insensitive
dynamics; these features expose the three injected anomaly types directly, so accuracy should clearly beat
label-linear at a much lower per-item cost (a few passes over 64 floats). If dev accuracy does not exceed
label-linear's (no dev numbers recorded yet, so compare by running both), or the residual features are no
better than the raw-amplitude features alone, the family does not work.
```

```python
"""label-arfeat: AR(2)-residual features + logistic head for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
Weights: int32 magic 0x31465241, nf, 0, 0; float32 phi1, phi2, mu[nf], sd[nf], w[nf], b."""
import json, struct, sys

import numpy as np

NF = 10
ITERS, LR, L2, EPS = 4000, 0.05, 1e-3, 1e-12


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def decode(X):
    return X.astype(np.float64) / 255.0 * 8.0 - 4.0


def fit_ar(X):
    """Pooled AR(2) least squares: x_t ~ phi1 x_{t-1} + phi2 x_{t-2} (deterministic normal equations)."""
    a = X[:, 1:-1].ravel()
    b = X[:, :-2].ravel()
    y = X[:, 2:].ravel()
    saa, sab, sbb = float(a @ a), float(a @ b), float(b @ b)
    say, sby = float(a @ y), float(b @ y)
    det = saa * sbb - sab * sab
    if abs(det) < EPS:
        return 0.0, 0.0
    return (sbb * say - sab * sby) / det, (saa * sby - sab * say) / det


def features(X, phi1, phi2):
    n, d = X.shape
    d1 = X[:, 1:] - X[:, :-1]
    d2 = X[:, 2:] - 2.0 * X[:, 1:-1] + X[:, :-2]
    r = X[:, 2:] - phi1 * X[:, 1:-1] - phi2 * X[:, :-2]
    if d >= 4:
        ar = r[:, 1:] * r[:, :-1]
        denom = np.sum(r * r, axis=1) + EPS
        ac = np.sum(ar, axis=1) / denom
    else:
        ac = np.zeros(n)
    F = np.empty((n, NF))
    F[:, 0] = np.max(np.abs(X), axis=1)
    F[:, 1] = np.mean(np.abs(X[:, d // 2:]), axis=1) - np.mean(np.abs(X[:, :d // 2]), axis=1)
    F[:, 2] = np.max(np.abs(d1), axis=1)
    F[:, 3] = np.max(np.abs(d2), axis=1)
    F[:, 4] = np.mean(np.abs(X) > 3.4, axis=1)
    F[:, 5] = np.max(np.abs(r), axis=1)
    F[:, 6] = np.mean(np.abs(r), axis=1)
    F[:, 7] = np.sqrt(np.mean(r * r, axis=1))
    F[:, 8] = ac
    F[:, 9] = F[:, 5] - F[:, 6]
    return F


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, -1)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    V = decode(X)
    phi1, phi2 = fit_ar(V)
    F = features(V, phi1, phi2)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < EPS] = 1.0
    Z = (F - mu) / sd
    n = len(y)
    w = np.zeros(NF)
    b = 0.0
    mw = np.zeros(NF); vw = np.zeros(NF)
    mb = 0.0; vb = 0.0
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        gw = Z.T @ (p - y) / n + L2 * w
        gb = float(np.mean(p - y))
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x31465241, NF, 0, 0)
    out += np.array([phi1, phi2], "<f8").astype("<f4").tobytes()
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + np.array([b], "<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-arfeat infer: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x31465241, nf, 0, 0; float32 phi1, phi2, mu[nf], sd[nf], w[nf], b. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31465241) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1];
    if (nf < 1 || nf > 4096 || nw != 16L + 4L * (3L * nf + 3)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *fl = (const float *)(hd + 4);
    double phi1 = fl[0], phi2 = fl[1];
    const float *mu = fl + 2, *sd = fl + 2 + nf, *w = fl + 2 + 2 * nf;
    double bias = fl[2 + 3 * nf];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *X = malloc(sizeof(double) * 4096), *r = malloc(sizeof(double) * 4096);
    if (!X || !r) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        int d = (int)k;
        if (d < 4 || d > 4096) { fprintf(stderr, "item %ld bad length %u\n", i, k); return 3; }
        for (int j = 0; j < d; j++) X[j] = (double)xi[j] / 255.0 * 8.0 - 4.0;
        double f[16];
        double maxa = 0, m1 = 0, m2 = 0, maxd1 = 0, maxd2 = 0;
        int clip = 0;
        for (int j = 0; j < d; j++) {
            double a = X[j] < 0 ? -X[j] : X[j];
            if (a > maxa) maxa = a;
            if (a > 3.4) clip++;
            if (j < d / 2) m1 += a; else m2 += a;
        }
        m1 /= d / 2; m2 += 0; m2 /= (d - d / 2);
        for (int j = 0; j + 1 < d; j++) {
            double a = X[j + 1] - X[j];
            if (a < 0) a = -a;
            if (a > maxd1) maxd1 = a;
        }
        for (int j = 0; j + 2 < d; j++) {
            double a = X[j + 2] - 2.0 * X[j + 1] + X[j];
            if (a < 0) a = -a;
            if (a > maxd2) maxd2 = a;
        }
        double maxr = 0, sr = 0, srr = 0, sar = 0;
        for (int j = 2; j < d; j++) {
            r[j - 2] = X[j] - phi1 * X[j - 1] - phi2 * X[j - 2];
            double a = r[j - 2] < 0 ? -r[j - 2] : r[j - 2];
            if (a > maxr) maxr = a;
            sr += a; srr += r[j - 2] * r[j - 2];
            if (j >= 3) sar += r[j - 2] * r[j - 3];
        }
        int nr = d - 2;
        double meanr = sr / nr, rmsr = srr / nr;
        double ac = (srr > 1e-12) ? sar / srr : 0.0;
        f[0] = maxa; f[1] = m2 - m1; f[2] = maxd1; f[3] = maxd2;
        f[4] = (double)clip / d; f[5] = maxr; f[6] = meanr; f[7] = rmsr;
        f[8] = ac; f[9] = maxr - meanr;
        if (nf > 16) { fprintf(stderr, "bad nf\n"); return 3; }
        double s = bias;
        for (int j = 0; j < nf; j++) s += w[j] * ((f[j] - (double)mu[j]) / (double)sd[j]);
        unsigned char out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```