```hypothesis
Family: featlog — hand-crafted anomaly features + logistic regression, with a custom infer.c.
Each 64-sample window is reduced to ~16 deterministic features designed for the three injected anomaly types:
max |z|-score and max second difference (spikes), median-filter residual (spikes), CUSUM max split and its
location (level shifts), high-frequency energy ratio, zero-crossing rate, and an 8-point periodogram with
per-half peak power/period (frequency changes). train.py standardizes features (mu/sd stored in the weights)
and fits softmax logistic regression with full-batch Adam (seed 1). infer.c recomputes the features in C and
does a dot product, so cost is a few thousand instructions per item — far below label-linear's 64×W table walk
only if features are cheap; expected ~2-4k ns-level cost with accuracy near anomfeat (0.975+) because the
features directly target the known anomaly mechanisms, which an additive byte table cannot express (it cannot
see three consecutive samples at once). If dev accuracy lands at or below label-linear (~0.96), the feature set
is not capturing frequency/shift anomalies well and the family fails.
```

```python
"""featlog: hand-crafted anomaly features + logistic regression for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Weights: int32 magic 0x46454131, F, C, 0; float32 mu[F], sd[F], W[F*C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, STEPS, LR, L2 = 1, 4000, 0.05, 1e-3
PERIODS = [4.0, 5.0, 6.0, 8.0, 11.0, 16.0, 21.0, 32.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(x):
    # x: (n, L) float64 signal values
    n, L = x.shape
    m = x.mean(axis=1)
    xc = x - m[:, None]
    v = (xc * xc).mean(axis=1)
    sd = np.sqrt(v) + 1e-9
    z = xc / sd[:, None]
    f = [np.abs(z).max(axis=1)]                                    # f1 max |z|
    d1 = np.diff(x, axis=1)
    f.append(np.abs(d1).max(axis=1) / sd)                          # f2 max |first diff| / sd
    dd = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]
    f.append(np.abs(dd).max(axis=1) / sd)                          # f3 max |second diff| / sd
    win = np.stack([x[:, i:i + L - 4] for i in range(5)], axis=0)
    med = np.median(win, axis=0)
    r = x[:, 2:-2] - med
    f.append(np.abs(r).max(axis=1) / sd)                           # f4 median-5 residual max / sd
    cs = np.cumsum(x, axis=1)
    tot = cs[:, -1]
    ts = np.arange(4, L - 3)
    pre = cs[:, ts - 1] / ts                                       # (n, T) mean of prefix
    suf = (tot[:, None] - cs[:, ts - 1]) / (L - ts)                # mean of suffix
    A = pre - suf
    ia = np.abs(A).argmax(axis=1)
    f.append(np.abs(A)[np.arange(n), ia] / sd)                     # f5 CUSUM max / sd
    f.append(ts[ia] / L)                                           # f6 split location
    f.append((d1 * d1).sum(axis=1) / ((L - 1) * v))                # f7 high-freq energy ratio
    f.append(((xc[:, 1:] * xc[:, :-1]) < 0).sum(axis=1) / (L - 1)) # f8 zero-crossing rate
    ang = 2.0 * math.pi * np.arange(L) / np.array(PERIODS)
    c = xc @ np.cos(ang).T                                         # (n, K)
    s = xc @ np.sin(ang).T
    p = (c * c + s * s) / (L * v[:, None])
    f.append(p.max(axis=1))                                        # f9 peak periodogram power
    f.append(p.argmax(axis=1) / len(PERIODS))                      # f10 peak period index
    h = L // 2
    ch = xc[:, :h] @ np.cos(2 * math.pi * np.arange(h) / np.array(PERIODS))
    sh = xc[:, :h] @ np.sin(2 * math.pi * np.arange(h) / np.array(PERIODS))
    p1 = (ch * ch + sh * sh) / (h * v[:, None])
    ch2 = xc[:, h:] @ np.cos(2 * math.pi * np.arange(L - h) / np.array(PERIODS))
    sh2 = xc[:, h:] @ np.sin(2 * math.pi * np.arange(L - h) / np.array(PERIODS))
    p2 = (ch2 * ch2 + sh2 * sh2) / ((L - h) * v[:, None])
    f.append(np.abs(p1.argmax(axis=1) - p2.argmax(axis=1)) / len(PERIODS))  # f11 peak period shift
    f.append(p1.max(axis=1) - p2.max(axis=1))                      # f12 peak power difference
    f.append((x[:, :8].mean(axis=1) - x[:, -8:].mean(axis=1)) / sd)         # f13 head-tail mean
    f.append((z ** 3).mean(axis=1))                                # f14 skewness
    f.append((z ** 4).mean(axis=1) - 3.0)                          # f15 excess kurtosis
    f.append(np.abs(d1).mean(axis=1) / sd)                         # f16 mean |first diff| / sd
    return np.stack(f, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    F = features(x)
    mu = F.mean(axis=0)
    sg = F.std(axis=0); sg[sg < 1e-12] = 1.0
    Z = ((F - mu) / sg).astype(np.float64)
    n = Z.shape[0]
    Y = np.zeros((n, C)); Y[np.arange(n), y] = 1.0
    rng = np.random.default_rng(SEED)
    W = rng.uniform(-0.1, 0.1, (Z.shape[1], C)); b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, STEPS + 1):
        S = Z @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(axis=0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x46454131, Z.shape[1], C, 0)
    out += mu.astype("<f4").tobytes() + sg.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* featlog: ./infer weights.bin in.rec N — recomputes anomaly features per window, logistic scoring.
 * Weights: int32 magic 0x46454131, F, C, 0; float32 mu[F], sd[F], W[F*C], b[C]. Output: 1-byte class. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define L 64
#define NP 8
static const double PERIODS[NP] = {4.0, 5.0, 6.0, 8.0, 11.0, 16.0, 21.0, 32.0};
#define F 16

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

static double med5(double *a) { /* median of 5, insertion sort */
    for (int i = 1; i < 5; i++) { double v = a[i]; int j = i - 1;
        while (j >= 0 && a[j] > v) { a[j + 1] = a[j]; j--; } a[j + 1] = v; }
    return a[2];
}

static void features(const unsigned char *b, double *f) {
    double x[L], m = 0, v = 0;
    for (int i = 0; i < L; i++) x[i] = b[i] * (8.0 / 255.0) - 4.0;
    for (int i = 0; i < L; i++) m += x[i];
    m /= L;
    double xc[L];
    for (int i = 0; i < L; i++) xc[i] = x[i] - m;
    for (int i = 0; i < L; i++) v += xc[i] * xc[i];
    v /= L;
    double sd = sqrt(v) + 1e-9;
    double f1 = 0, f2 = 0, f3 = 0, f4 = 0, zk = 0, zk4 = 0;
    double dmax = 0, dm1 = 0, dsum = 0;
    double cs[L];
    for (int i = 0; i < L; i++) {
        if (fabs(xc[i]) / sd > f1) f1 = fabs(xc[i]) / sd;
        zk += xc[i] / sd * xc[i] / sd * xc[i] / sd;
        zk4 += xc[i] / sd * xc[i] / sd * xc[i] / sd * xc[i] / sd;
        cs[i] = (i ? cs[i - 1] : 0.0) + x[i];
    }
    for (int i = 0; i + 1 < L; i++) {
        double d = fabs(x[i + 1] - x[i]);
        if (d > dmax) dmax = d;
        dm1 += d;
    }
    for (int i = 0; i + 2 < L; i++) {
        double dd = fabs(x[i + 2] - 2.0 * x[i + 1] + x[i]);
        if (dd > f3) f3 = dd;
    }
    f3 /= sd;
    for (int i = 2; i + 2 < L; i++) {
        double a[5] = {x[i - 2], x[i - 1], x[i], x[i + 1], x[i + 2]};
        double r = fabs(x[i] - med5(a));
        if (r > f4) f4 = r;
    }
    f4 /= sd;
    double f5 = 0; int t5 = 0;
    for (int t = 4; t < L - 3; t++) {
        double A = cs[t - 1] / t - (cs[L - 1] - cs[t - 1]) / (L - t);
        if (fabs(A) > f5) { f5 = fabs(A); t5 = t; }
    }
    f5 /= sd;
    int zc = 0;
    for (int i = 0; i + 1 < L; i++) if (xc[i] * xc[i + 1] < 0) zc++;
    /* periodogram over the full window */
    double pmax = 0; int parg = 0;
    double p1max = 0, p2max = 0; int a1 = 0, a2 = 0;
    int h = L / 2;
    for (int k = 0; k < NP; k++) {
        double c = 0, s = 0, c1 = 0, s1 = 0, c2 = 0, s2 = 0;
        for (int i = 0; i < L; i++) {
            double w = 2.0 * M_PI * i / PERIODS[k];
            c += xc[i] * cos(w); s += xc[i] * sin(w);
        }
        double p = (c * c + s * s) / (L * v);
        if (p > pmax) { pmax = p; parg = k; }
        for (int i = 0; i < h; i++) {
            double w = 2.0 * M_PI * i / PERIODS[k];
            c1 += xc[i] * cos(w); s1 += xc[i] * sin(w);
        }
        double q1 = (c1 * c1 + s1 * s1) / (h * v);
        if (q1 > p1max) { p1max = q1; a1 = k; }
        for (int i = h; i < L; i++) {
            double w = 2.0 * M_PI * (i - h) / PERIODS[k];
            c2 += xc[i] * cos(w); s2 += xc[i] * sin(w);
        }
        double q2 = (c2 * c2 + s2 * s2) / ((L - h) * v);
        if (q2 > p2max) { p2max = q2; a2 = k; }
    }
    double head = 0, tail = 0;
    for (int i = 0; i < 8; i++) head += x[i];
    for (int i = L - 8; i < L; i++) tail += x[i];
    f[0] = f1;
    f[1] = dmax / sd;
    f[2] = f3;
    f[3] = f4;
    f[4] = f5;
    f[5] = (double)t5 / L;
    f[6] = dsum; /* placeholder, set below */
    f[6] = 0.0;
    { double acc = 0; for (int i = 0; i + 1 < L; i++) { double d = x[i + 1] - x[i]; acc += d * d; }
      f[6] = acc / ((L - 1) * v); }
    f[7] = (double)zc / (L - 1);
    f[8] = pmax;
    f[9] = (double)parg / NP;
    f[10] = (double)(a1 > a2 ? a1 - a2 : a2 - a1) / NP;
    f[11] = p1max - p2max;
    f[12] = (head - tail) / 8.0 / sd;
    f[13] = zk / L;
    f[14] = zk4 / L - 3.0;
    f[15] = dm1 / (L - 1) / sd;
    (void)zk4; (void)zk;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46454131) { fprintf(stderr, "bad weights\n"); return 3; }
    int Fw = hd[1], C = hd[2];
    if (Fw != F || C != 2 || nw != 16 + 4L * (2 * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sg = mu + F, *W = sg + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }
        double f[F], s[2];
        features(xi, f);
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int j = 0; j < F; j++) {
            double z = ((float)f[j] - mu[j]) / sg[j];
            s[0] += z * W[(long)j * C]; s[1] += z * W[(long)j * C + 1];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        unsigned char rec[1] = {best};
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout); fwrite(rec, 1, 1, stdout);
    }
    return 0;
}
```