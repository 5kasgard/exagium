```hypothesis
Family: label-anfeat — a handcrafted-feature logistic detector for anomaly windows.
Idea: the three injected anomalies are each visible in cheap statistics of the decoded 64-sample series:
spike -> max deviation from the median and max |first difference|; level shift -> second-half mean minus
first-half mean; frequency change -> change in mean |diff|, zero-crossing rate and lag-1 autocorrelation
between halves. A logistic model over these 12 features and their squares (24 dims) should separate the
classes far better than a per-byte linear table, at a tiny fraction of the inference cost (~64 adds vs a
64x256 table walk). Failure mode: if the dev accuracy does not clearly beat label-linear (or the majority
floor + noise), the frequency-change class is not captured by these statistics and the family fails.
```

```python
"""label-anfeat: handcrafted time-series feature logistic regression for 64-sample anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, stdlib+numpy, single thread)
Weights: int32 magic 0x414E4631, m (=24), 2, 0; then float64 center[m], scale[m], w[m], bias."""
import json, struct, sys
import numpy as np

M_RAW = 12
SEED = 1
EPOCHS, LR, L2 = 4000, 0.5, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def raw_feats(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d = np.diff(x, axis=1)
    med = np.median(x, axis=1)
    xc = x - med[:, None]

    def ac1(a):  # lag-1 autocorr of each row
        a = a - a.mean(axis=1, keepdims=True)
        num = (a[:, :-1] * a[:, 1:]).sum(1)
        den = (a[:, :-1] ** 2).sum(1) + (a[:, 1:] ** 2).sum(1)
        return num / np.where(den > 0, den, 1.0)

    def zcr(dd):  # sign-change rate of the difference series
        s = np.sign(dd)
        return (np.diff(s, axis=1) != 0).mean(axis=1)

    f = np.stack([
        np.abs(xc).max(1),                       # 0 spike
        np.abs(d).max(1),                        # 1 spike
        np.abs(d).mean(1),                       # 2
        d.std(1),                                # 3
        x[:, 32:].mean(1) - x[:, :32].mean(1),   # 4 level shift
        np.abs(d[:, 32:]).mean(1) - np.abs(d[:, :32]).mean(1),  # 5 freq change
        zcr(d),                                  # 6
        zcr(d[:, 31:]) - zcr(d[:, :31]),         # 7 freq change
        x.max(1) - x.min(1),                     # 8
        x.std(1),                                # 9
        ac1(x[:, :32]),                          # 10 freq change
        ac1(x[:, 32:]),                          # 11 freq change
    ], axis=1)
    return f


def phi(f):
    return np.concatenate([f, f * f], axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    f = raw_feats(X)
    P = phi(f)
    mu, sd = P.mean(0), P.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Z = (P - mu) / sd
    n, m = Z.shape
    w = np.zeros(m)
    b = 0.0
    mvel = np.zeros(m)
    vvel = 0.0
    t = 0
    for _ in range(EPOCHS):
        t += 1
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) / n
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        mvel = 0.9 * mvel + 0.1 * gw
        vvel = 0.999 * vvel + 0.001 * gb * gb
        w -= LR * mvel / (np.sqrt(1 - 0.9 ** t) * 1.0) / 1.0 * 0 + LR * mvel  # momentum only, deterministic
        b -= LR * vvel / (np.sqrt(1 - 0.999 ** t) + 1e-8)
    out = struct.pack("<4i", 0x414E4631, m, 2, 0)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += w.astype("<f8").tobytes() + struct.pack("<d", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anfeat: ./infer weights.bin in.rec N — 64-byte windows, output one byte 0/1. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define M_RAW 12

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
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t hd[4];
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(hd, wb, 16);
    if (hd[0] != 0x414E4631 || hd[1] != 2 * M_RAW) { fprintf(stderr, "bad weights\n"); return 3; }
    long m = hd[1];
    long need = 16 + 8L * (m + m + m + 1);
    if (nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 16);
    const double *sd = mu + m;
    const double *w  = sd + m;
    double bias = *(const double *)(sd + 2 * m);
    for (long j = 0; j < m; j++) if (!(sd[j] > 0.0)) { fprintf(stderr, "bad scale\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[M_RAW], P[2 * M_RAW];
    unsigned char label[1];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *r = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double xv[64], d[63];
        for (int j = 0; j < 64; j++) xv[j] = r[j] * (8.0 / 255.0) - 4.0;
        for (int j = 0; j < 63; j++) d[j] = xv[j + 1] - xv[j];
        double med;
        {
            double s[64]; memcpy(s, xv, sizeof s);
            qsort(s, 64, sizeof(double), cmp_dbl);
            med = 0.5 * (s[31] + s[32]);
        }
        double amax = 0, admax = 0, sumad = 0, sumd = 0, sumd2 = 0;
        double sum1 = 0, sum2 = 0, sumad1 = 0, sumad2 = 0;
        double xmin = xv[0], xmax = xv[0], sumx = 0, sumx2 = 0;
        for (int j = 0; j < 64; j++) {
            double a = xv[j] - med; if (a < 0) a = -a; if (a > amax) amax = a;
            if (xv[j] < xmin) xmin = xv[j]; if (xv[j] > xmax) xmax = xv[j];
            sumx += xv[j]; sumx2 += xv[j] * xv[j];
        }
        for (int j = 0; j < 63; j++) {
            double a = d[j]; if (a < 0) a = -a;
            if (a > admax) admax = a;
            sumad += a; sumd += d[j]; sumd2 += d[j] * d[j];
            if (j < 31) sumad1 += a; else sumad2 += a;
            if (j < 32) sum1 += xv[j]; else sum2 += xv[j];
        }
        double md = sumd / 63.0, vd = sumd2 / 63.0 - md * md;
        double sdv = vd > 0 ? sqrt(vd) : 0.0;
        double zcr1 = 0, zcr2 = 0;
        for (int j = 0; j + 1 < 63; j++) {
            int ch = (d[j] > 0 && d[j + 1] < 0) || (d[j] < 0 && d[j + 1] > 0);
            if (j + 1 < 31) zcr1 += ch; else zcr2 += ch;
        }
        zcr1 /= 30.0; zcr2 /= 32.0;
        double a1[32], a2[32], m1 = 0, m2 = 0;
        for (int j = 0; j < 32; j++) { a1[j] = xv[j]; m1 += xv[j]; a2[j] = xv[j + 32]; m2 += xv[j + 32]; }
        m1 /= 32.0; m2 /= 32.0;
        double n1 = 0, dd1 = 0, n2 = 0, dd2 = 0;
        for (int j = 0; j < 31; j++) {
            double u = a1[j] - m1, v = a1[j + 1] - m1;
            n1 += u * v; dd1 += u * u + v * v;
            u = a2[j] - m2; v = a2[j + 1] - m2;
            n2 += u * v; dd2 += u * u + v * v;
        }
        double mx = sumx / 64.0, vx = sumx2 / 64.0 - mx * mx;
        f[0]  = amax;
        f[1]  = admax;
        f[2]  = sumad / 63.0;
        f[3]  = sdv;
        f[4]  = sum2 / 32.0 - sum1 / 32.0;
        f[5]  = sumad2 / 31.0 - sumad1 / 31.0;
        f[6]  = (zcr1 * 30.0 + zcr2 * 32.0) / 62.0;
        f[7]  = zcr2 - zcr1;
        f[8]  = xmax - xmin;
        f[9]  = vx > 0 ? sqrt(vx) : 0.0;
        f[10] = dd1 > 0 ? n1 / dd1 : 0.0;
        f[11] = dd2 > 0 ? n2 / dd2 : 0.0;
        for (int j = 0; j < M_RAW; j++) { P[j] = f[j]; P[M_RAW + j] = f[j] * f[j]; }
        double s = bias;
        for (long j = 0; j < m; j++) s += w[j] * ((P[j] - mu[j]) / sd[j]);
        label[0] = s > 0.0 ? 1 : 0;
        put_rec(stdout, label, 1);
    }
    return 0;
}
```