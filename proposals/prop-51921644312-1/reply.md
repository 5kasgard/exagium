```hypothesis
Family: label-sigfeat — a signal-feature logistic classifier for anomaly windows. Instead of learning
per-byte tables, train.py extracts 13 deterministic per-window statistics in float64: mean, std, linear
slope, amplitude and index of the best single sinusoid (DFT f=1..8), residual std after removing
mean+slope+that sinusoid, max deviation from the median, max/mean absolute first difference, max absolute
second difference, first/second-half mean gap, high-frequency energy fraction, and max deviation of an
8-sample running mean from the global mean. A multinomial logistic regression on z-scored features is
trained with full-batch Adam. Spikes, level shifts and frequency changes each perturb a different subset
of these features, so a linear head on them should separate the 10% anomalous windows far better than the
per-byte linear table, which must spend capacity rediscovering time structure. Cost per item is ~one pass
over 64 bytes with a handful of trig calls, well below an MLP. Failure mode: if anomalies are not captured
by these statistics (e.g. subtle phase changes), dev accuracy will fall to or below the ~0.895 majority
floor or below label-linear; that outcome rejects the family.
```

```python
"""label-sigfeat: signal-feature logistic classifier for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG needed)
Features (float64, per 64-sample window decoded as v = byte/255*8 - 4):
 mean, std, linear slope, best-DFT amplitude (f=1..8), best-f index, residual std after removing
 mean+slope+best sinusoid, max |v-median|, max |2nd diff|, mean |1st diff|, |mean(half2)-mean(half1)|,
 high-frequency energy fraction (f>=9 over f>=1, DFT powers), max |8-sample running mean - mean|,
 max |1st diff|.
Model: multinomial logistic regression on z-scored features, full-batch Adam, L2.
Weights format: int32 magic 0x52464531, F, C, d; float32 mu[F], sd[F], W[F][C] (row-major f*C+c), b[C]."""
import json, struct, sys

import numpy as np

EPOCHS, LR, L2 = 800, 0.05, 1e-3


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
    v = X / 255.0 * 8.0 - 4.0
    t = np.arange(d, dtype=np.float64)
    mean = v.mean(1)
    vc = v - mean[:, None]
    std = np.sqrt((vc * vc).mean(1))
    tc = t - t.mean()
    slope = (vc @ tc) / (tc @ tc)
    K = min(8, d // 2 - 1) if d >= 4 else 0
    if K >= 1:
        ang = 2 * np.pi * np.outer(np.arange(1, K + 1), t) / d
        Cm, Sm = np.cos(ang), np.sin(ang)
        A = v @ Cm.T
        B = v @ Sm.T
        amp = 2 * np.sqrt(A * A + B * B) / d
        best = amp.argmax(1)
        amax = amp[np.arange(n), best]
        G = np.empty((n, d, 4))
        G[:, :, 0] = 1.0
        G[:, :, 1] = tc
        G[:, :, 2] = Cm[best]
        G[:, :, 3] = Sm[best]
        GtG = np.einsum("ndi,ndj->nij", G, G) + 1e-6 * np.eye(4)
        Gtv = np.einsum("ndi,nd->ni", G, v)
        w = np.linalg.solve(GtG, Gtv)
        r = v - np.einsum("ni,ndi->nd", w, G)
        resid = np.sqrt((r * r).mean(1))
    else:
        best = np.zeros(n)
        amax = np.zeros(n)
        resid = std.copy()
    med = np.median(v, axis=1)
    f6 = np.abs(v - med[:, None]).max(1)
    d1 = np.abs(np.diff(v, axis=1))
    f8 = d1.mean(1)
    f12 = d1.max(1)
    d2 = v[:, 2:] - 2 * v[:, 1:-1] + v[:, :-2]
    f7 = np.abs(d2).max(1)
    h1 = v[:, :d // 2].mean(1)
    h2 = v[:, d // 2:].mean(1)
    f9 = np.abs(h2 - h1)
    KH = d // 2 - 1
    if KH >= 1:
        ang2 = 2 * np.pi * np.outer(np.arange(1, KH + 1), t) / d
        P = (v @ np.cos(ang2).T) ** 2 + (v @ np.sin(ang2).T) ** 2
        tot = P.sum(1)
        hi = P[:, 8:].sum(1) if P.shape[1] > 8 else np.zeros(n)
        f10 = hi / np.maximum(tot, 1e-12)
    else:
        f10 = np.zeros(n)
    w8 = min(8, d // 2)
    if w8 >= 1:
        cs = np.concatenate([np.zeros((n, 1)), np.cumsum(v, axis=1)], axis=1)
        run = (cs[:, w8:] - cs[:, :-w8]) / w8
        f11 = np.abs(run - mean[:, None]).max(1)
    else:
        f11 = np.zeros(n)
    return np.stack([mean, std, slope, amax, best.astype(np.float64), resid,
                     f6, f7, f8, f9, f10, f11, f12], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-8] = 1.0
    Z = (F - mu) / sd
    Y = np.eye(C)[y]
    k = F.shape[1]
    W = np.zeros((k, C))
    b = np.zeros(C)
    mW = np.zeros_like(W)
    vW = np.zeros_like(W)
    mb = np.zeros_like(b)
    vb = np.zeros_like(b)
    n = len(Z)
    for t in range(1, EPOCHS + 1):
        s = Z @ W + b
        s -= s.max(1, keepdims=True)
        P = np.exp(s)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW
        vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x52464531, k, C, d)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigfeat: ./infer weights.bin in.rec N
 * Recomputes the 13 signal features per window (see train.py) in double, z-scores them with the
 * stored mu/sd and takes the argmax linear score. Weights: int32 magic 0x52464531, F, C, d;
 * float32 mu[F], sd[F], W[F][C], b[C]. Output: one byte per record, the class index. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 512
#define NF 13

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
    return (x > y) - (x < y);
}

static void solve4(double A[4][4], double *b) {
    for (int c = 0; c < 4; c++) {
        int p = c;
        for (int r = c + 1; r < 4; r++) if (fabs(A[r][c]) > fabs(A[p][c])) p = r;
        if (p != c) {
            for (int j = 0; j < 4; j++) { double t = A[c][j]; A[c][j] = A[p][j]; A[p][j] = t; }
            double t = b[c]; b[c] = b[p]; b[p] = t;
        }
        for (int r = c + 1; r < 4; r++) {
            double m = A[r][c] / A[c][c];
            for (int j = c; j < 4; j++) A[r][j] -= m * A[c][j];
            b[r] -= m * b[c];
        }
    }
    for (int c = 3; c >= 0; c--) {
        double s = b[c];
        for (int j = c + 1; j < 4; j++) s -= A[c][j] * b[j];
        b[c] = s / A[c][c];
    }
}

static void features(const unsigned char *xi, int d, double *f) {
    double v[MAXD], tmp[MAXD];
    if (d < 4 || d > MAXD) { for (int i = 0; i < NF; i++) f[i] = 0.0; return; }
    double mean = 0.0;
    for (int t = 0; t < d; t++) { v[t] = xi[t] / 255.0 * 8.0 - 4.0; mean += v[t]; }
    mean /= d;
    double std = 0.0, slope = 0.0, tcd = 0.0;
    for (int t = 0; t < d; t++) {
        double vc = v[t] - mean, tc = t - (d - 1) / 2.0;
        std += vc * vc; slope += vc * tc; tcd += tc * tc;
    }
    std = sqrt(std / d);
    slope /= tcd;
    int K = d / 2 - 1 < 8 ? d / 2 - 1 : 8;
    double amax = 0.0; int best = 0;
    for (int k = 1; k <= K; k++) {
        double A = 0.0, B = 0.0;
        for (int t = 0; t < d; t++) {
            double a = 2.0 * M_PI * k * t / d;
            A += v[t] * cos(a); B += v[t] * sin(a);
        }
        double amp = 2.0 * sqrt(A * A + B * B) / d;
        if (amp > amax) { amax = amp; best = k; }
    }
    /* residual after removing mean + slope + best sinusoid */
    double GtG[4][4] = {{0}}, Gtv[4] = {0}, w4[4];
    for (int t = 0; t < d; t++) {
        double tc = t - (d - 1) / 2.0, a = 2.0 * M_PI * best * t / d;
        double g[4] = {1.0, tc, cos(a), sin(a)};
        for (int i = 0; i < 4; i++) {
            Gtv[i] += g[i] * v[t];
            for (int j = 0; j < 4; j++) GtG[i][j] += g[i] * g[j];
        }
    }
    for (int i = 0; i < 4; i++) GtG[i][i] += 1e-6;
    solve4(GtG, Gtv);
    for (int i = 0; i < 4; i++) w4[i] = Gtv[i];
    double resid = 0.0;
    for (int t = 0; t < d; t++) {
        double tc = t - (d - 1) / 2.0, a = 2.0 * M_PI * best * t / d;
        double r = v[t] - (w4[0] + w4[1] * tc + w4[2] * cos(a) + w4[3] * sin(a));
        resid += r * r;
    }
    resid = sqrt(resid / d);
    /* median (even d: mean of two middle values) */
    memcpy(tmp, v, sizeof(double) * d);
    qsort(tmp, d, sizeof(double), cmpd);
    double med = (d % 2) ? tmp[d / 2] : (tmp[d / 2 - 1] + tmp[d / 2]) / 2.0;
    double f6 = 0.0;
    for (int t = 0; t < d; t++) { double a = fabs(v[t] - med); if (a > f6) f6 = a; }
    double s1 = 0.0, m1 = 0.0, f12 = 0.0, f7 = 0.0;
    for (int t = 1; t < d; t++) {
        double a = fabs(v[t] - v[t - 1]);
        s1 += a; if (a > f12) f12 = a;
    }
    f8 = s1 / (d - 1); (void)m1;
    for (int t = 2; t < d; t++) {
        double a = fabs(v[t] - 2.0 * v[t - 1] + v[t - 2]);
        if (a > f7) f7 = a;
    }
    double h1 = 0.0, h2 = 0.0;
    for (int t = 0; t < d / 2; t++) h1 += v[t];
    for (int t = d / 2; t < d; t++) h2 += v[t];
    h1 /= (d / 2); h2 /= (d - d / 2);
    double f9 = fabs(h2 - h1);
    /* high-frequency energy fraction over DFT bins f=1..d/2-1 */
    double tot = 0.0, hi = 0.0;
    int KH = d / 2 - 1;
    for (int k = 1; k <= KH; k++) {
        double A = 0.0, B = 0.0;
        for (int t = 0; t < d; t++) {
            double a = 2.0 * M_PI * k * t / d;
            A += v[t] * cos(a); B += v[t] * sin(a);
        }
        double p = A * A + B * B;
        tot += p;
        if (k >= 9) hi += p;
    }
    double f10 = tot > 1e-12 ? hi / tot : 0.0;
    /* max |running mean (w8) - global mean| */
    int w8 = d / 2 < 8 ? d / 2 : 8;
    double f11 = 0.0;
    for (int s = 0; s + w8 <= d; s++) {
        double r = 0.0;
        for (int t = s; t < s + w8; t++) r += v[t];
        r = fabs(r / w8 - mean);
        if (r > f11) f11 = r;
    }
    f[0] = mean; f[1] = std; f[2] = slope; f[3] = amax; f[4] = (double)best; f[5] = resid;
    f[6] = f6; f[7] = f7; f[8] = f8; f[9] = f9; f[10] = f10; f[11] = f11; f[12] = f12;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x52464531) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2], d = hd[3];
    if (F != NF || C < 1 || C > 256 || d < 1 ||
        nw != 16 + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF], z[NF], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, d, f);
        for (int j = 0; j < F; j++) z[j] = (f[j] - (double)mu[j]) / (double)sd[j];
        for (int c = 0; c < C; c++) {
            double s = (double)b[c];
            for (int j = 0; j < F; j++) s += z[j] * (double)W[(long)j * C + c];
            sc[c] = s;
        }
        unsigned char bestc = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[bestc]) bestc = (unsigned char)c;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&bestc, 1, 1, stdout);
    }
    return 0;
}
```