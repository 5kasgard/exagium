```hypothesis
Family: label-fstat — a small hand-crafted statistical-feature detector + logistic head.
The anomaly types in the card (isolated ±8 sd spike, +6 sd level shift, frequency change) are exactly what
window-level robust statistics expose: max robust z-score, max first/second difference, half-vs-half mean shift,
zero-crossing-count change, and per-half std / lag-1-autocorr / mean-|diff| contrasts. A linear model on ~9 such
features should separate the 10% anomalous windows far better than a per-byte linear table, which must learn the
same statistics implicitly from raw byte tables. Cost is tiny: O(64) work per item, no tables. If dev accuracy does
not beat label-linear (or the C features diverge from training features and score poorly), the hypothesis fails —
e.g. if the noise/sinusoid variability already makes robust per-window stats uninformative.
```

```python
"""label-fstat: robust per-window statistics + logistic regression for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features (computed identically in infer.c, doubles throughout): with med = median(x), r = 1.4826*MAD(x) (min 1),
d = diff(x), dd = diff(x,2), halves L=x[:h], R=x[h:]:
  f0 max|x-med|/r, f1 max|d|/r, f2 max|dd|/r, f3 (meanL-meanR)/(r/4), f4 |meanL-meanR|/(r/4),
  f5 |zcL-zcR| (sign crossings of x-med), f6 |stdL-stdR|/r, f7 |acL-acR| (lag-1 autocorr),
  f8 |mean|dL|-mean|dR||/(r+1)
Features standardized with training mean/sd; logistic head trained full-batch Adam (lr 0.05, 4000 steps).
Weights file: int32 magic 0x31545346, int32 d, int32 nf, then float64 mu[nf], sd[nf], w[nf], bias."""
import json, struct, sys

import numpy as np

SEED, LR, STEPS = 1, 0.05, 4000
MAGIC = 0x31545346


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    X = X.astype(np.float64)
    n, d = X.shape
    h = d // 2
    med = np.median(X, axis=1)
    mad = np.median(np.abs(X - med[:, None]), axis=1)
    r = 1.4826 * mad
    r = np.maximum(r, 1.0)
    xm = X - med[:, None]
    f0 = np.abs(xm).max(axis=1) / r
    D = np.diff(X, axis=1)
    DD = np.diff(X, 2, axis=1)
    f1 = np.abs(D).max(axis=1) / r
    f2 = np.abs(DD).max(axis=1) / r
    mL, mR = X[:, :h].mean(axis=1), X[:, h:].mean(axis=1)
    shift = mL - mR
    f3 = shift / (r / 4.0)
    f4 = np.abs(shift) / (r / 4.0)
    pos = xm > 0
    zcL = np.abs(np.diff(pos[:, :h].astype(np.int8), axis=1)).sum(axis=1)
    zcR = np.abs(np.diff(pos[:, h:].astype(np.int8), axis=1)).sum(axis=1)
    f5 = np.abs(zcL - zcR).astype(np.float64)
    sL, sR = X[:, :h].std(axis=1), X[:, h:].std(axis=1)
    f6 = np.abs(sL - sR) / r

    def ac(H, M):
        Z = H - M[:, None]
        return (Z[:, :-1] * Z[:, 1:]).mean(axis=1) / (Z.var(axis=1) + 1e-12)
    f7 = np.abs(ac(X[:, :h], mL) - ac(X[:, h:], mR))
    aL, aR = np.abs(D[:, :h - 1]).mean(axis=1), np.abs(D[:, h:]).mean(axis=1)
    f8 = np.abs(aL - aR) / (r + 1.0)
    return np.stack([f0, f1, f2, f3, f4, f5, f6, f7, f8], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d >= 8 and d % 2 == 0
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    nf = F.shape[1]
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Z = (F - mu) / sd
    Z = np.concatenate([Z, np.ones((len(Z), 1))], axis=1)
    rng = np.random.default_rng(SEED)
    w = np.zeros(nf + 1)
    m = np.zeros(nf + 1)
    v = np.zeros(nf + 1)
    for t in range(1, STEPS + 1):
        p = 1.0 / (1.0 + np.exp(-Z @ w))
        g = Z.T @ (p - y) / len(y)
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, d, nf)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += w[:nf].astype("<f8").tobytes() + struct.pack("<d", float(w[nf]))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fstat infer: ./infer weights.bin in.rec N
 * Recomputes the per-window statistics (same formulas, doubles) and applies the logistic head.
 * Weights: int32 magic 0x31545346, int32 d, int32 nf, float64 mu[nf], sd[nf], w[nf], bias. Output: 1 byte class. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x31545346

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
    return x < y ? -1 : x > y ? 1 : 0;
}

static double median64(const double *x, int n, double *tmp) {
    memcpy(tmp, x, sizeof(double) * n);
    qsort(tmp, n, sizeof(double), cmp_dbl);
    return n % 2 ? tmp[n / 2] : 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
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
    int32_t magic, d, nf;
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&nf, wb + 8, 4);
    if (magic != MAGIC || nf < 1 || nf > 64 || d < 8 || d % 2 ||
        nw != 12L + 24L * nf + 8) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 12), *sd = mu + nf,
                 *w = sd + nf, bias = *(const double *)(wb + 12 + 24L * nf);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int h = d / 2;
    double *xs = malloc(sizeof(double) * d), *tmp = malloc(sizeof(double) * d);
    double *f = malloc(sizeof(double) * nf);
    unsigned char cls[1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xs[j] = (double)xi[j];
        double med = median64(xs, d, tmp);
        for (int j = 0; j < d; j++) tmp[j] = fabs(xs[j] - med);
        double mad = median64(tmp, d, tmp);
        double r = 1.4826 * mad; if (r < 1.0) r = 1.0;
        double maxa = 0, maxd = 0, maxdd = 0;
        for (int j = 0; j < d; j++) { double a = fabs(xs[j] - med); if (a > maxa) maxa = a; }
        for (int j = 0; j + 1 < d; j++) { double a = fabs(xs[j + 1] - xs[j]); if (a > maxd) maxd = a; }
        for (int j = 0; j + 2 < d; j++) { double a = fabs(xs[j + 2] - 2.0 * xs[j + 1] + xs[j]); if (a > maxdd) maxdd = a; }
        double mL = 0, mR = 0, sL = 0, sR = 0;
        for (int j = 0; j < h; j++) mL += xs[j];
        for (int j = h; j < d; j++) mR += xs[j];
        mL /= h; mR /= d - h;
        for (int j = 0; j < h; j++) sL += (xs[j] - mL) * (xs[j] - mL);
        for (int j = h; j < d; j++) sR += (xs[j] - mR) * (xs[j] - mR);
        sL = sqrt(sL / h); sR = sqrt(sR / (d - h));
        int zcL = 0, zcR = 0;
        for (int j = 0; j + 1 < h; j++) if ((xs[j] > med) != (xs[j + 1] > med)) zcL++;
        for (int j = h; j + 1 < d; j++) if ((xs[j] > med) != (xs[j + 1] > med)) zcR++;
        double zL = 0, zR = 0, vL = 0, vR = 0, aL = 0, aR = 0;
        for (int j = 0; j + 1 < h; j++) { double u = xs[j] - mL, vv = xs[j + 1] - mL; zL += u * vv; vL += u * u; aL += fabs(xs[j + 1] - xs[j]); }
        for (int j = h; j + 1 < d; j++) { double u = xs[j] - mR, vv = xs[j + 1] - mR; zR += u * vv; vR += u * u; aR += fabs(xs[j + 1] - xs[j]); }
        aL /= h - 1; aR /= d - h - 1;
        double shift = mL - mR, q = r / 4.0;
        f[0] = maxa / r;
        f[1] = maxd / r;
        f[2] = maxdd / r;
        f[3] = shift / q;
        f[4] = fabs(shift) / q;
        f[5] = fabs((double)(zcL - zcR));
        f[6] = fabs(sL - sR) / r;
        f[7] = fabs(zL / (vL + 1e-12) - zR / (vR + 1e-12));
        f[8] = fabs(aL - aR) / (r + 1.0);
        double s = bias;
        for (int j = 0; j < nf && j < 9; j++) s += w[j] * ((f[j] - mu[j]) / sd[j]);
        cls[0] = s > 0.0 ? 1 : 0;
        put_rec(stdout, cls, 1);
    }
    return 0;
}
```