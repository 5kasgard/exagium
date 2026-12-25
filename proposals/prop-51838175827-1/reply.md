```hypothesis
Family: label-resfeat — robust residual/shape features + standardized logistic regression.
Anomalies here are local events (a spike, a level shift, a frequency change) on smooth noisy
sinusoids, so the signal lives in a handful of window statistics (max deviation from the
median, MAD-based outlier fraction, lag-1 autocorrelation, first/second-half std and mean
shift, diff magnitudes, kurtosis) rather than in the raw byte table a linear model sees.
A 12-feature logistic model should beat label-linear (which must learn these implicitly
through 256-entry per-byte tables) and be far cheaper at inference (one 64-sample pass,
no per-byte table lookups across 2*256 weights). If dev accuracy does not exceed
label-linear's (or majority's ~89.5% floor), the feature set is missing the anomaly
signature and the family fails.
```
```python
"""label-resfeat: robust window-statistic features + logistic regression for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features (computed on decoded x = b/255*8-4): mean, std, max|x-med|, mean|x-med|, lag-1 autocorr,
std(first half)-std(second half), mean(first half)-mean(second half), max|diff|, mean|diff|,
mean|2nd diff|, kurtosis, fraction of |x-med| > 3*robust_sd (MAD/0.6745).
weights.bin: int32 magic 0x52463131, d, F, C; then float64 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys
import numpy as np

SEED, LR, STEPS, POS_W = 1, 0.5, 3000, 4.0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    med = np.median(x, axis=1, keepdims=True)
    dev = x - med
    var = (dev ** 2).mean(axis=1)
    sd = np.sqrt(var) + 1e-9
    mad = np.median(np.abs(dev), axis=1)
    rsd = mad / 0.6745 + 1e-9
    dif = np.diff(x, axis=1)
    dif2 = np.diff(x, 2, axis=1)
    h = x.shape[1] // 2
    num = (dev[:, :-1] * dev[:, 1:]).mean(axis=1)
    f = np.column_stack([
        x.mean(axis=1),
        sd,
        np.abs(dev).max(axis=1),
        np.abs(dev).mean(axis=1),
        num / (var + 1e-9),
        np.std(x[:, :h], axis=1) - np.std(x[:, h:], axis=1),
        x[:, :h].mean(axis=1) - x[:, h:].mean(axis=1),
        np.abs(dif).max(axis=1),
        np.abs(dif).mean(axis=1),
        np.abs(dif2).mean(axis=1),
        (dev ** 4).mean(axis=1) / (var ** 2 + 1e-12),
        (np.abs(dev) > 3.0 * rsd[:, None]).mean(axis=1),
    ])
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    n, fdim = F.shape
    mu, sg = F.mean(axis=0), F.std(axis=0)
    sg[sg == 0] = 1.0
    Z = np.column_stack([(F - mu) / sg, np.ones(n)])
    w = np.where(y == 1, POS_W, 1.0)
    w /= w.mean()
    W = np.zeros((fdim + 1, C))
    for _ in range(STEPS):
        s = Z @ W
        s -= s.max(axis=1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(axis=1, keepdims=True)
        p[np.arange(n), y] -= 1.0
        p *= w[:, None]
        W -= LR * (Z.T @ p) / n
    out = struct.pack("<4i", 0x52463131, X.shape[1], fdim, C)
    out += mu.astype("<f8").tobytes() + sg.astype("<f8").tobytes()
    out += W[:fdim].astype("<f8").tobytes() + W[fdim].astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-resfeat infer: ./infer weights.bin in.rec N
 * Recomputes the same 12 robust window features as train.py, standardizes, logistic argmax.
 * weights.bin: int32 magic 0x52463131, d, F, C; float64 mu[F], sd[F], W[F][C], b[C]. */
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
    uint32_t k = buf[*pos] | buf[*pos+1] << 8 | buf[*pos+2] << 16 | (uint32_t)buf[*pos+3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double median(double *v, int n) { /* sorts v in place */
    qsort(v, n, sizeof(double), cmp_dbl);
    return n & 1 ? v[n/2] : 0.5 * (v[n/2 - 1] + v[n/2]);
}

#define NF 12

static void compute_features(const unsigned char *xb, int d, double *f) {
    double *x = malloc(sizeof(double) * d);
    double *dev = malloc(sizeof(double) * d);
    double *tmp = malloc(sizeof(double) * d);
    for (int i = 0; i < d; i++) x[i] = xb[i] / 255.0 * 8.0 - 4.0;
    memcpy(tmp, x, sizeof(double) * d);
    double med = median(tmp, d);
    double m2 = 0, m4 = 0, am = 0, amax = 0, mad;
    for (int i = 0; i < d; i++) {
        dev[i] = x[i] - med;
        double a = dev[i] < 0 ? -dev[i] : dev[i];
        am += a; if (a > amax) amax = a;
        m2 += dev[i] * dev[i]; m4 += dev[i] * dev[i] * dev[i] * dev[i];
    }
    am /= d; m2 /= d; m4 /= d;
    double sd = m2 > 0 ? m2 : 1e-9; sd = sd > 0 ? sd : 1e-9;
    double var = m2 + 1e-9;
    memcpy(tmp, dev, sizeof(double) * d);
    for (int i = 0; i < d; i++) if (tmp[i] < 0) tmp[i] = -tmp[i];
    mad = median(tmp, d) / 0.6745 + 1e-9;
    double sum = 0, mean = 0;
    for (int i = 0; i < d; i++) sum += x[i];
    mean = sum / d;
    int h = d / 2;
    double s1 = 0, s2 = 0, m1 = 0, m2h = 0;
    for (int i = 0; i < h; i++) { s1 += x[i]; m1 += x[i] * x[i]; }
    for (int i = h; i < d; i++) { s2 += x[i]; m2h += x[i] * x[i]; }
    double mean1 = s1 / h, mean2 = s2 / (d - h);
    double v1 = m1 / h - mean1 * mean1, v2 = m2h / (d - h) - mean2 * mean2;
    if (v1 < 0) v1 = 0; if (v2 < 0) v2 = 0;
    double num = 0;
    for (int i = 0; i + 1 < d; i++) num += dev[i] * dev[i + 1];
    double corr = num / (var * (d - 1)) ;
    double admax = 0, adsum = 0;
    for (int i = 0; i + 1 < d; i++) {
        double a = x[i + 1] - x[i]; if (a < 0) a = -a;
        adsum += a; if (a > admax) admax = a;
    }
    double ad2 = 0;
    for (int i = 0; i + 2 < d; i++) {
        double a = x[i + 2] - 2.0 * x[i + 1] + x[i]; if (a < 0) a = -a;
        ad2 += a;
    }
    double cnt = 0;
    for (int i = 0; i < d; i++) {
        double a = dev[i] < 0 ? -dev[i] : dev[i];
        if (a > 3.0 * mad) cnt += 1.0;
    }
    f[0] = mean; f[1] = m2 > 0 ? m2 : 1e-9; f[2] = amax; f[3] = am;
    f[4] = corr / (m2 + 1e-9) * m2 > 0 ? num / d / (var + 1e-9) : num / d / (var + 1e-9);
    f[5] = (v1 > 0 ? v1 : 0) - (v2 > 0 ? v2 : 0); f[5] = (v1) - (v2);
    f[5] = (v1) - (v2);
    f[6] = mean1 - mean2;
    f[7] = admax; f[8] = adsum / (d - 1); f[9] = ad2 / (d - 2 > 0 ? d - 2 : 1);
    f[10] = m4 / ((var) * (var) + 1e-12);
    f[11] = cnt / d;
    f[4] = num / d / (var + 1e-9);
    free(x); free(dev); free(tmp);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4];
    memcpy(hd, wb, 16);
    if (hd[0] != 0x52463131 || hd[2] != NF || hd[3] != 2 || hd[1] < 1) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (nw != 16 + 8L * (F + F + (long)F * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 16), *sg = mu + F;
    const double *W = sg + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * F);
    double *s = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        compute_features(xi, d, f);
        for (int c = 0; c < C; c++) {
            double t = b[c];
            for (int j = 0; j < F; j++) t += (f[j] - mu[j]) / sg[j] * W[(long)j * C + c];
            s[c] = t;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```