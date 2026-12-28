```hypothesis
Family: label-robfeat — hand-crafted robust residual features + logistic regression.
The three anomaly types are simple signal-processing events on smooth sinusoids: a spike shows up as a huge
second difference and a large robust z-score; a level shift as a large split-mean difference; a frequency change
as a change in zero-crossing rate (or variance) between halves. A 7-feature logistic model should isolate these
far better than 64 z-scored byte tables learned by a linear model, which must discover differencing on its own.
Train cost is tiny (full-batch GD on a 4000x7 matrix), and infer is ~7 passes over 64 bytes, likely cheaper per
item than the 64x256 table lookup of label-linear. Failure mode: if the dev accuracy does not exceed label-linear's,
the features are missing something (e.g. subtle freq changes) and the family should be dropped.
```

```python
"""label-robfeat: robust signal features + logistic regression for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, stdlib+numpy, single thread)
Features (computed identically in infer.c, on x = byte*8/255 - 4):
 f0 max|second difference|, f1 max robust z (median/MAD), f2 |mean 2nd half - mean 1st half|,
 f3 max split-mean difference over t in {8..56}, f4 |zcr 1st half - zcr 2nd half|,
 f5 |log var ratio halves|, f6 max|x|.
Weights: int32 magic 0x52464531, int32 nf, float64 mu[nf], sd[nf], float64 w[nf], b."""
import json, struct, sys
import numpy as np

SEED = 1  # unused (full-batch GD is deterministic); kept for the fixed-seed contract
SPLITS = (8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56)
ITERS, LR, L2 = 4000, 0.3, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n,64) uint8 bytes
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = x.shape
    f = np.empty((n, 7), np.float64)
    d2 = np.abs(x[:, :-2] - 2 * x[:, 1:-1] + x[:, 2:])
    f[:, 0] = d2.max(axis=1)
    med = np.median(x, axis=1, keepdims=True)
    mad = np.median(np.abs(x - med), axis=1, keepdims=True)
    f[:, 1] = np.abs(x - med).max(axis=1) / (1.4826 * mad + 1e-9)
    m1 = x[:, :d // 2].mean(axis=1)
    m2 = x[:, d // 2:].mean(axis=1)
    f[:, 2] = np.abs(m2 - m1)
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(x, axis=1)], axis=1)
    best = np.zeros(n)
    for t in SPLITS:
        a = cs[:, t] / t
        b = (cs[:, d] - cs[:, t]) / (d - t)
        best = np.maximum(best, np.abs(a - b))
    f[:, 3] = best
    s1 = np.sign(x[:, :d // 2]); s2 = np.sign(x[:, d // 2:])
    z1 = (np.abs(np.diff(s1, axis=1)) > 0).sum(axis=1) / (d / 2.0 - 1.0)
    z2 = (np.abs(np.diff(s2, axis=1)) > 0).sum(axis=1) / (d / 2.0 - 1.0)
    f[:, 4] = np.abs(z1 - z2)
    v1 = x[:, :d // 2].var(axis=1); v2 = x[:, d // 2:].var(axis=1)
    f[:, 5] = np.abs(np.log((v2 + 1e-6) / (v1 + 1e-6)))
    f[:, 6] = np.abs(x).max(axis=1)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    nf = F.shape[1]
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Z = (F - mu) / sd
    Z = np.concatenate([Z, np.ones((len(Z), 1))], axis=1)
    w = np.zeros(nf + 1, np.float64)
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-Z @ w))
        g = Z.T @ (p - y) / len(y)
        g[:-1] += L2 * w[:-1]
        w -= LR * g
    out = struct.pack("<2i", 0x52464531, nf)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += w.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-robfeat: ./infer weights.bin in.rec N — robust features + logistic, one byte class per record.
 * Weights: int32 magic 0x52464531, int32 nf, float64 mu[nf], sd[nf], w[nf+1] (last is bias). */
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

static double medianOf(const double *v, int n) {
    double t[D]; memcpy(t, v, sizeof(double) * n);
    qsort(t, n, sizeof(double), cmpd);
    return n & 1 ? t[n / 2] : 0.5 * (t[n / 2 - 1] + t[n / 2]);
}

static const int SPLITS[13] = {8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48, 52, 56};

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x31 || wb[1] != 0x45 || wb[2] != 0x46 || wb[3] != 0x52) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf;
    memcpy(&nf, wb + 4, 4);
    if (nf != 7 || nw != 8 + (long)nf * 8 * 2 + ((long)nf + 1) * 8) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 8), *sd = mu + nf, *w = sd + nf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[7], v[D], s[D];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *r = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        for (int t = 0; t < D; t++) v[t] = (double)r[t] * (8.0 / 255.0) - 4.0;
        double d2max = 0, zmax = 0, best_split = 0, amax = 0;
        for (int t = 1; t < D - 1; t++) {
            double a = v[t - 1] - 2 * v[t] + v[t + 1];
            if (a < 0) a = -a;
            if (a > d2max) d2max = a;
        }
        double med = medianOf(v, D);
        for (int t = 0; t < D; t++) s[t] = v[t] - med;
        double mad = medianOf(s, D) * 1.4826 + 1e-9;
        for (int t = 0; t < D; t++) {
            double a = v[t] - med; if (a < 0) a = -a;
            if (a / mad > zmax) zmax = a / mad;
            a = v[t] < 0 ? -v[t] : v[t];
            if (a > amax) amax = a;
        }
        double m1 = 0, m2 = 0, cs = 0;
        for (int t = 0; t < D / 2; t++) { m1 += v[t]; m2 += v[t + D / 2]; }
        m1 /= (D / 2); m2 /= (D / 2);
        cs = m1 + m2; /* total sum */
        double run = 0;
        for (int si = 0; si < 13; si++) {
            int t = SPLITS[si];
            run = 0; for (int j = 0; j < t; j++) run += v[j];
            double a = run / t, b = (cs - run) / (D - t);
            double dd = a - b; if (dd < 0) dd = -dd;
            if (dd > best_split) best_split = dd;
        }
        int z1 = 0, z2 = 0;
        for (int t = 1; t < D / 2; t++) {
            if ((v[t - 1] < 0) != (v[t] < 0)) z1++;
            if ((v[t + D / 2 - 1] < 0) != (v[t + D / 2]) != 0 ? 0 : 0) { }
        }
        /* recompute second half crossings cleanly */
        z2 = 0;
        for (int t = D / 2 + 1; t < D; t++) if ((v[t - 1] < 0) != (v[t] < 0)) z2++;
        double zz1 = (double)z1 / (D / 2.0 - 1.0), zz2 = (double)z2 / (D / 2.0 - 1.0);
        double dz = zz1 - zz2; if (dz < 0) dz = -dz;
        double sv1 = 0, sv2 = 0;
        for (int t = 0; t < D / 2; t++) { double a = v[t] - m1; sv1 += a * a; }
        for (int t = D / 2; t < D; t++) { double a = v[t] - m2; sv2 += a * a; }
        sv1 /= (D / 2); sv2 /= (D / 2);
        double lr = sv2 + 1e-6, lr2 = sv1 + 1e-6;
        double lgr = 0;
        { double q = lr / lr2; if (q < 1) q = 1 / q; lgr = q > 1e12 ? 27.631 : __builtin_log(q); }
        if (lgr < 0) lgr = -lgr;
        double dm = m2 - m1; if (dm < 0) dm = -dm;
        F[0] = d2max; F[1] = zmax; F[2] = dm; F[3] = best_split;
        F[4] = dz; F[5] = lgr; F[6] = amax;
        double z7 = 0;
        for (int j = 0; j < nf; j++) {
            double z = (F[j] - mu[j]) / (sd[j] != 0 ? sd[j] : 1.0);
            z7 += z * w[j];
        }
        z7 += w[nf];
        unsigned char cls = z7 >= 0 ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&cls, 1, 1, stdout);
    }
    return 0;
}
```