```hypothesis
Family: label-residfeat — robust residual/spectral features per 64-sample window (spike vs moving-average-excluding-center residual, level shift between halves, difference statistics, half-to-half zero-crossing and second-difference energy ratios, MAD/kurtosis outliers), fed to a plain L2 logistic classifier.
Why: the anomalies are physically structured (spike, +6sd level shift, frequency change), so ~10 hand-crafted, scale-normalized features separate them far better than 64 free per-byte ordinal weights in label-linear, which must also model the sinusoid itself. Cost per item is ~10 flops-heavy features on 64 bytes — far cheaper than a 64x256 table walk.
Failure mode: if dev accuracy is not above label-linear's (and the majority 89.5% floor), or features misfire (e.g. frequency changes too gradual), the hypothesis is refuted; tuning used only on the last 20% of train.in.
```

```python
"""label-residfeat: hand-crafted robust residual/spectral features + L2 logistic.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, numpy only)
Features per 64-byte window (decoded v = x/255*8-4):
 f1  max |v - mean(4 neighbours at lag 1,2)|              (spike)
 f2  second-largest such residual, non-adjacent index     (spike)
 f3  |mean(v[32:]) - mean(v[:32])| / sd                   (level shift)
 f4  std(d1)/sd   f5 std(d2)/sd   f6 max|d1|/sd           (roughness)
 f7  |zero-crossings second half - first half| / 8        (frequency change)
 f8  max|v-median|/MAD                                    (robust outlier)
 f9  kurtosis of v                                        (heavy tails)
 f10 log( mean|d2| second half / mean|d2| first half )     (frequency change)
Weights: int32 magic 0x52465331, nf; float32 mu[nf], isd[nf], w[nf], b."""
import json, struct, sys
import numpy as np

MAGIC = 0x52465331


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    V = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n, d = V.shape
    pad = np.pad(V, ((0, 0), (2, 2)), mode="edge")
    nb = (pad[:, :-4] + pad[:, 1:-3] + pad[:, 3:-1] + pad[:, 4:]) / 4.0
    ar = np.abs(V - nb)
    f1 = ar.max(1)
    ar2 = ar.copy()
    imax = ar.argmax(1)
    for i in range(n):
        ar2[i, max(0, imax[i] - 2):min(d, imax[i] + 3)] = -1.0
    f2 = ar2.max(1)
    sd = V.std(1); sd[sd < 1e-9] = 1.0
    mu = V.mean(1)
    f3 = np.abs(V[:, 32:].mean(1) - V[:, :32].mean(1)) / sd
    d1 = np.diff(V, axis=1)
    d2 = np.diff(V, 2, axis=1)
    f4 = d1.std(1) / sd
    f5 = d2.std(1) / sd
    f6 = np.abs(d1).max(1) / sd
    vm = V - mu[:, None]
    zc = (vm[:, 1:] * vm[:, :-1]) < 0
    f7 = np.abs(zc[:, 32:].sum(1) - zc[:, :32].sum(1)) / 8.0
    med = np.median(V, 1)
    mad = np.median(np.abs(V - med[:, None]), 1); mad[mad < 1e-9] = 1.0
    f8 = np.abs(V - med[:, None]).max(1) / mad
    f9 = ((vm / sd[:, None]) ** 4).mean(1)
    e2a = np.abs(d2[:, :31]).mean(1) + 1e-9
    e2b = np.abs(d2[:, 31:]).mean(1) + 1e-9
    f10 = np.log(e2b / e2a)
    return np.stack([f1, f2, f3, f4, f5, f6, f7, f8, f9, f10], axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    mu = F.mean(0)
    sd = F.std(0); sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    n, k = Z.shape
    w = np.zeros(k); b = 0.0
    lr, l2, iters = 0.5, 1e-3, 4000
    for _ in range(iters):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) / n
        gw = Z.T @ g + l2 * w
        gb = g.sum()
        w -= lr * gw
        b -= lr * gb
    out = struct.pack("<ii", MAGIC, k)
    out += np.concatenate([mu, sd, w, [b]]).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-residfeat: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x52465331, nf; float32 mu[nf], isd[nf], w[nf], b.
 * Output: one byte per record, 1 if logistic score > 0 else 0. */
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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double median(const double *v, int n) {
    double t[64];
    memcpy(t, v, sizeof(double) * n);
    qsort(t, n, sizeof(double), cmpd);
    return n & 1 ? t[n / 2] : 0.5 * (t[n / 2 - 1] + t[n / 2]);
}

#define NF 10

static void features(const unsigned char *xb, double *F) {
    double v[64], d1[63], d2[62];
    for (int i = 0; i < 64; i++) v[i] = (double)xb[i] / 255.0 * 8.0 - 4.0;
    double ar[64];
    int imax = 0;
    for (int i = 0; i < 64; i++) {
        int a = i - 2 < 0 ? 0 : i - 2, b = i - 1 < 0 ? 0 : i - 1;
        int c = i + 1 > 63 ? 63 : i + 1, e = i + 2 > 63 ? 63 : i + 2;
        double nb = (v[a] + v[b] + v[c] + v[e]) / 4.0;
        ar[i] = fabs(v[i] - nb);
        if (ar[i] > ar[imax]) imax = i;
    }
    F[0] = ar[imax];
    double f2 = -1.0;
    for (int i = 0; i < 64; i++)
        if ((i < imax - 2 || i > imax + 2) && ar[i] > f2) f2 = ar[i];
    F[1] = f2;
    double mu = 0; for (int i = 0; i < 64; i++) mu += v[i]; mu /= 64.0;
    double var = 0; for (int i = 0; i < 64; i++) var += (v[i] - mu) * (v[i] - mu); var /= 64.0;
    double sd = sqrt(var); if (sd < 1e-9) sd = 1.0;
    double m1 = 0, m2 = 0;
    for (int i = 0; i < 32; i++) { m1 += v[i]; m2 += v[32 + i]; }
    F[2] = fabs(m2 - m1) / 32.0 / sd;
    for (int i = 0; i < 63; i++) d1[i] = v[i + 1] - v[i];
    for (int i = 0; i < 62; i++) d2[i] = v[i + 2] - 2.0 * v[i + 1] + v[i];
    double m = 0; for (int i = 0; i < 63; i++) m += d1[i]; m /= 63.0;
    double vv = 0; for (int i = 0; i < 63; i++) vv += (d1[i] - m) * (d1[i] - m); vv /= 63.0;
    F[3] = sqrt(vv) / sd;
    m = 0; for (int i = 0; i < 62; i++) m += d2[i]; m /= 62.0;
    vv = 0; for (int i = 0; i < 62; i++) vv += (d2[i] - m) * (d2[i] - m); vv /= 62.0;
    F[4] = sqrt(vv) / sd;
    double mx = 0; for (int i = 0; i < 63; i++) if (fabs(d1[i]) > mx) mx = fabs(d1[i]);
    F[5] = mx / sd;
    int z1 = 0, z2 = 0;
    for (int j = 0; j < 63; j++) {
        int z = ((v[j + 1] - mu) * (v[j] - mu) < 0);
        if (j < 32) z1 += z; else z2 += z;
    }
    F[6] = fabs((double)(z2 - z1)) / 8.0;
    double med = median(v, 64), madv[64];
    for (int i = 0; i < 64; i++) madv[i] = fabs(v[i] - med);
    double mad = median(madv, 64); if (mad < 1e-9) mad = 1.0;
    double mxd = 0; for (int i = 0; i < 64; i++) if (madv[i] > mxd) mxd = madv[i];
    F[7] = mxd / mad;
    double k4 = 0; for (int i = 0; i < 64; i++) { double t = (v[i] - mu) / sd; k4 += t * t * t * t; }
    F[8] = k4 / 64.0;
    double ea = 0, eb = 0;
    for (int i = 0; i < 31; i++) ea += fabs(d2[i]);
    for (int i = 31; i < 62; i++) eb += fabs(d2[i]);
    F[9] = log((eb / 31.0 + 1e-9) / (ea / 31.0 + 1e-9));
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t magic, nf;
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != 0x52465331 || nf != NF ||
        nw != 8 + 4L * (3 * NF + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8);
    const float *isd = mu + NF, *w = isd + NF;
    float bf; memcpy(&bf, wb + 8 + 4 * 3 * NF, 4);
    double b = bf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, F);
        double s = b;
        for (int j = 0; j < NF; j++) s += w[j] * ((F[j] - mu[j]) * isd[j]);
        unsigned char out = s > 0.0 ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout); fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```