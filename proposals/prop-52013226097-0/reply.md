```hypothesis
Family: dsp-logistic — a physics-motivated feature detector. The three injected anomaly types (spike, level shift, frequency change) each have a hand-designed, nearly parameter-free statistic: robust residual vs a 5-point median filter (spikes), prefix/suffix mean gaps at three splits (level shifts), and per-half Goertzel amplitudes at integer cycles (frequency changes), plus generic stats (max z, diff mean/rms). A balanced logistic regression over ~17 features should separate the 10% positives far better than a linear model on raw byte tables, at ~2-3x lower inference cost (no 64x256 table walk). Failure mode: if the injections are shaped differently than the card describes (e.g. smooth, not step/spike), the tuned threshold will not beat label-linear dev accuracy; then the family should be dropped.
```
```python
"""dsp-logistic: hand-crafted DSP features (median-filter residual, split means,
half-window Goertzel amplitudes) + balanced logistic regression, threshold tuned
on the card's tuning split (last 20% of train.in in file order).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
weights.bin: int32 magic 0x31505344, F, d, 0; float32 mu[F], sd[F], w[F], b, thr."""
import json, struct, sys
import numpy as np

D = 64
KK = range(1, 9)
CS = {k: np.cos(2 * np.pi * k * np.arange(32) / 32.0) for k in KK}
SN = {k: np.sin(2 * np.pi * k * np.arange(32) / 32.0) for k in KK}


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Xb):
    X = Xb.astype(np.float64) * 8.0 / 255.0 - 4.0
    n = len(X)
    pad = np.pad(X, ((0, 0), (2, 2)), mode="edge")
    med = np.median(np.stack([pad[:, i:i + D] for i in range(5)]), axis=0)
    e = np.sort(np.abs(X - med), axis=1)[:, ::-1]
    sd = X.std(axis=1)
    sd[sd < 1e-9] = 1.0
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(X, axis=1)], axis=1)
    def m(s, t): return (cs[:, t] - cs[:, s]) / (t - s)
    lvl = [np.abs(m(0, 16) - m(16, 64)) / sd,
           np.abs(m(0, 32) - m(32, 64)) / sd,
           np.abs(m(0, 48) - m(48, 64)) / sd]
    A1 = np.stack([np.hypot(X[:, :32] @ CS[k], X[:, :32] @ SN[k]) for k in KK], axis=1)
    A2 = np.stack([np.hypot(X[:, 32:] @ CS[k], X[:, 32:] @ SN[k]) for k in KK], axis=1)
    r = np.abs(A1 - A2) / (A1 + A2 + 1e-6)
    dom = np.abs(A1.argmax(1) - A2.argmax(1)).astype(np.float64)
    pr = A2.max(1) / (A1.max(1) + 1e-6)
    mx = np.abs(X).max(1) / sd
    d = np.abs(np.diff(X, axis=1))
    F = np.stack([e[:, 0] / sd, e[:, 1] / sd] + lvl +
                 [r[:, 1], r[:, 2], r[:, 3], r[:, 4], r[:, 5], r[:, 6], r[:, 7],
                  dom, pr, mx, d.mean(1) / sd,
                  np.sqrt((d ** 2).mean(1)) / sd], axis=1)
    return F


def main():
    json.load(open(sys.argv[1]))
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = len(y)
    F = features(Xb)
    mu, s = F.mean(0), F.std(0)
    s[s < 1e-9] = 1.0
    Z = (F - mu) / s
    npos = max(y.sum(), 1.0)
    nneg = max(n - y.sum(), 1.0)
    wgt = np.where(y > 0, n / (2 * npos), n / (2 * nneg))
    w = np.zeros(Z.shape[1]); b = 0.0
    mw = np.zeros_like(w); vw = np.zeros_like(w); mb = 0.0; vb = 0.0
    lr = 0.1
    for t in range(1, 501):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = (p - y) * wgt / n
        gw = Z.T @ g
        gb = g.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= lr * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= lr * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    ns = int(round(0.2 * n))          # tuning split: last 20% of train.in, file order
    ptr = 1.0 / (1.0 + np.exp(-(Z[n - ns:] @ w + b)))
    yt = y[n - ns:]
    best_thr, best_acc = 0.5, -1.0
    for thr in np.arange(0.01, 0.995, 0.005):
        acc = ((ptr > thr).astype(np.float64) == yt).mean()
        if acc > best_acc:
            best_acc, best_thr = acc, float(thr)
    out = struct.pack("<4i", 0x31505344, Z.shape[1], D, 0)
    out += mu.astype("<f8").tobytes() + s.astype("<f8").tobytes()
    out += w.astype("<f8").tobytes()
    out += struct.pack("<ddd", float(b), best_thr, 0.0)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* dsp-logistic inference: ./infer weights.bin in.rec N
 * weights: int32 magic 0x31505344, F, d, 0; float64 mu[F], sd[F], w[F], b, thr, pad. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F, d, rsv;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&d, wb + 8, 4); memcpy(&rsv, wb + 12, 4);
    if (magic != 0x31505344 || F < 1 || F > 256 || d < 1) { fprintf(stderr, "bad weights\n"); return 3; }
    long need = 16 + 8L * (3 * F + 3);
    if (nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 16);
    const double *sd = mu + F, *W = sd + F;
    double bias, thr;
    memcpy(&bias, W + F, 8); memcpy(&thr, W + F + 1, 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out1;
    double X[64], med[64], e[64], cs[65], A1[8], A2[8], f[256], w5[5];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int D = d;
        for (int j = 0; j < D; j++) X[j] = xi[j] * 8.0 / 255.0 - 4.0;
        /* median filter of 5, edge-padded */
        for (int j = 0; j < D; j++) {
            for (int t = 0; t < 5; t++) {
                int ii = j + t - 2; if (ii < 0) ii = 0; if (ii >= D) ii = D - 1;
                w5[t] = X[ii];
            }
            qsort(w5, 5, sizeof(double), cmpd);
            med[j] = w5[2];
            e[j] = fabs(X[j] - med[j]);
        }
        double e1 = 0, e2 = 0;                       /* top two residuals */
        for (int j = 0; j < D; j++) {
            if (e[j] > e1) { e2 = e1; e1 = e[j]; } else if (e[j] > e2) e2 = e[j];
        }
        double m = 0; for (int j = 0; j < D; j++) m += X[j]; m /= D;
        double v = 0; for (int j = 0; j < D; j++) { double t0 = X[j] - m; v += t0 * t0; }
        double s = sqrt(v / D); if (s < 1e-9) s = 1e-9;
        cs[0] = 0; for (int j = 0; j < D; j++) cs[j + 1] = cs[j] + X[j];
        double lvl[3];
        int sp[3] = {16, 32, 48};
        for (int t = 0; t < 3; t++) {
            double a = cs[sp[t]] / sp[t], b0 = (cs[D] - cs[sp[t]]) / (D - sp[t]);
            lvl[t] = fabs(a - b0) / s;
        }
        int H = D / 2;
        for (int kk = 1; kk <= 8; kk++) {
            double c1 = 0, s1 = 0, c2 = 0, s2 = 0;
            for (int j = 0; j < H; j++) {
                double ph = 2 * M_PI * kk * j / H;
                c1 += X[j] * cos(ph); s1 += X[j] * sin(ph);
                c2 += X[H + j] * cos(ph); s2 += X[H + j] * sin(ph);
            }
            A1[kk - 1] = hypot(c1, s1); A2[kk - 1] = hypot(c2, s2);
        }
        int a1 = 0, a2 = 0; double m1 = A1[0], m2 = A2[0];
        for (int kk = 1; kk < 8; kk++) {
            if (A1[kk] > m1) { m1 = A1[kk]; a1 = kk; }
            if (A2[kk] > m2) { m2 = A2[kk]; a2 = kk; }
        }
        double dm = 0, dv = 0;
        for (int j = 1; j < D; j++) { double t0 = fabs(X[j] - X[j - 1]); dm += t0; dv += t0 * t0; }
        dm /= (D - 1); dv = sqrt(dv / (D - 1));
        double mx = 0; for (int j = 0; j < D; j++) if (fabs(X[j]) > mx) mx = fabs(X[j]);
        int idx = 0;
        f[idx++] = e1 / s; f[idx++] = e2 / s;
        f[idx++] = lvl[0]; f[idx++] = lvl[1]; f[idx++] = lvl[2];
        for (int kk = 2; kk <= 8; kk++)
            f[idx++] = fabs(A1[kk - 1] - A2[kk - 1]) / (A1[kk - 1] + A2[kk - 1] + 1e-6);
        f[idx++] = (double)(a1 > a2 ? a1 - a2 : a2 - a1);
        f[idx++] = m2 / (m1 + 1e-6);
        f[idx++] = mx / s;
        f[idx++] = dm / s;
        f[idx++] = dv / s;
        if (idx != F) { fprintf(stderr, "feature mismatch %d != %d\n", idx, F); return 3; }
        double sc = bias;
        for (int t = 0; t < F; t++) sc += W[t] * (f[t] - mu[t]) / sd[t];
        out1 = sc > thr ? 1 : 0;
        put_rec(stdout, &out1, 1);
    }
    return 0;
}
```