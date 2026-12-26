```hypothesis
Family: label-anofeat — hand-crafted anomaly-signal features (spike, level-shift, spectral/frequency descriptors) computed per 64-byte window, standardized, then a small softmax linear model trained in numpy and exported as float weights.
Why: the anomalies are generative and structural — a single-point spike, a mean shift, or a frequency change — so a handful of deterministic statistics (max deviation from median, best prefix-split mean gap, half-window high-frequency energy ratio, zero-crossing asymmetry, lag-1 autocorrelation) separate classes almost linearly, which 64 per-byte table weights in label-linear cannot express compactly. Cost per item is ~one pass over 64 bytes plus a 64-sort and a 13x2 dot product, comparable to or cheaper than the 64x256 table walk.
Training is closed-form-free but tiny (4000x13 logistic regression, full-batch Adam, fully deterministic, byte-identical weights on rerun).
Failure mode: if the checker's anomalies are not captured by these statistics (e.g. subtle phase changes only), dev accuracy will sit at or below label-linear's; that result would falsify the hypothesis.
```
```python
"""label-anofeat: hand-crafted anomaly statistics + softmax linear head.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG needed)
Features per 64-byte window (bytes as raw values):
 0 mean, 1 std, 2 median, 3 max|x-median|, 4 max|diff|, 5 std(diff),
 6 max over split k of |mean(x[:k])-mean(x[k:])|, 7 zero-crossings (of x-mean),
 8 zc(first half)-zc(second half), 9 log10 energy(second-diff, first half / second half),
 10 lag-1 autocorrelation, 11 feat6/std, 12 feat3/std.
Format: int32 magic 0x41464C31, F, C, d; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys
import numpy as np

F = 13
STEPS, LR, L2 = 2000, 0.05, 1e-4
MAGIC = 0x41464C31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    n, d = X.shape
    Xf = X.astype(np.float64)
    m = Xf.mean(1)
    s = Xf.std(1)
    s = np.where(s < 1e-12, 1e-12, s)
    Xs = np.sort(Xf, 1)
    med = (Xs[:, d // 2 - 1] + Xs[:, d // 2]) / 2.0
    xs = Xf - m[:, None]
    f3 = np.abs(Xf - med[:, None]).max(1)
    df = np.diff(Xf, axis=1)
    f4 = np.abs(df).max(1)
    f5 = df.std(1)
    P = np.cumsum(Xf, 1)
    k = np.arange(1, d, dtype=np.float64)
    L = np.abs(P[:, :-1] / k - (P[:, -1][:, None] - P[:, :-1]) / (d - k))
    f6 = L.max(1)
    tr = (xs[:, :-1] * xs[:, 1:]) < 0.0          # 63 transitions
    f7 = tr.sum(1).astype(np.float64)
    f8 = tr[:, :d // 2].sum(1).astype(np.float64) - tr[:, d // 2:].sum(1).astype(np.float64)
    sd2 = Xf[:, 2:] - 2.0 * Xf[:, 1:-1] + Xf[:, :-2]
    e1 = (sd2[:, :d // 2 - 1] ** 2).sum(1)
    e2 = (sd2[:, d // 2 - 1:] ** 2).sum(1)
    f9 = np.log10((e1 + 1e-6) / (e2 + 1e-6))
    den = (xs ** 2).sum(1)
    den = np.where(den < 1e-12, 1e-12, den)
    f10 = (xs[:, :-1] * xs[:, 1:]).sum(1) / den
    f11 = f6 / s
    f12 = f3 / s
    return np.stack([m, s, med, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12], 1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Fx = feats(X)                                 # (n, F) float64
    mu = Fx.mean(0)
    sd = Fx.std(0)
    sd = np.where(sd < 1e-12, 1e-12, sd)
    Z = (Fx - mu) / sd
    n = Z.shape[0]
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((F, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, STEPS + 1):
        S = Z @ W + b
        S = S - S.max(1, keepdims=True)
        Pm = np.exp(S); Pm /= Pm.sum(1, keepdims=True)
        G = (Pm - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = (struct.pack("<4i", MAGIC, F, C, d)
           + mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
           + W.astype("<f4").tobytes() + b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Header: int32 magic 0x41464C31, F, C, d; float32 mu[F], sd[F], W[F][C], b[C].
 * Each input record is d bytes; output is one byte: argmax class (first max wins). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MAXD 64
#define MAXF 16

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

static void features(const unsigned char *x, int d, double *f) {
    double a[MAXD], xs[MAXD], df[MAXD], sd2[MAXD], P[MAXD];
    double m = 0, s = 0, med, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12;
    int i, j;
    for (i = 0; i < d; i++) { a[i] = (double)x[i]; m += a[i]; }
    m /= d;
    for (i = 0; i < d; i++) xs[i] = a[i] - m;
    for (i = 0; i < d; i++) s += xs[i] * xs[i];
    s = sqrt(s / d); if (s < 1e-12) s = 1e-12;
    for (i = 1; i < d; i++) { double v = a[i]; for (j = i - 1; j >= 0 && a[j] > v; j--) a[j + 1] = a[j]; a[j + 1] = v; }
    med = (a[d / 2 - 1] + a[d / 2]) / 2.0;
    f3 = 0;
    for (i = 0; i < d; i++) { double v = fabs((double)x[i] - med); if (v > f3) f3 = v; }
    int nd = d - 1;
    { double dm = 0, dv = 0; f4 = 0;
      for (i = 0; i < nd; i++) { df[i] = (double)x[i + 1] - (double)x[i]; dm += df[i]; if (fabs(df[i]) > f4) f4 = fabs(df[i]); }
      dm /= nd;
      for (i = 0; i < nd; i++) dv += (df[i] - dm) * (df[i] - dm);
      f5 = sqrt(dv / nd); }
    P[0] = x[0];
    for (i = 1; i < d; i++) P[i] = P[i - 1] + x[i];
    f6 = 0;
    for (i = 0; i < d - 1; i++) {
        double k = i + 1;
        double L = fabs(P[i] / k - (P[d - 1] - P[i]) / (d - k));
        if (L > f6) f6 = L;
    }
    { int z1 = 0, z2 = 0;
      for (i = 0; i < d - 1; i++) if (xs[i] * xs[i + 1] < 0.0) { if (i < d / 2) z1++; else z2++; }
      f7 = (double)(z1 + z2); f8 = (double)z1 - (double)z2; }
    { int n2 = d - 2, e1n = d / 2 - 1; double e1 = 0, e2 = 0;
      for (i = 0; i < n2; i++) {
          double v = (double)x[i + 2] - 2.0 * (double)x[i + 1] + (double)x[i];
          if (i < e1n) e1 += v * v; else e2 += v * v;
      }
      f9 = log10((e1 + 1e-6) / (e2 + 1e-6)); }
    { double den = 0, num = 0;
      for (i = 0; i < d; i++) den += xs[i] * xs[i];
      if (den < 1e-12) den = 1e-12;
      for (i = 0; i < d - 1; i++) num += xs[i] * xs[i + 1];
      f10 = num / den; }
    f11 = f6 / s; f12 = f3 / s;
    f[0] = m; f[1] = s; f[2] = med; f[3] = f3; f[4] = f4; f[5] = f5; f[6] = f6;
    f[7] = f7; f[8] = f8; f[9] = f9; f[10] = f10; f[11] = f11; f[12] = f12;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x41464C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2], d = hd[3];
    if (F != 13 || C < 1 || C > 256 || d < 1 || d > MAXD ||
        nw != 16 + 4L * (3L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F, *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[MAXF];
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, d, f);
        double sc[256];
        for (int c = 0; c < C; c++) sc[c] = b[c];
        for (int j = 0; j < F; j++) {
            double z = (f[j] - mu[j]) / sd[j];
            for (int c = 0; c < C; c++) sc[c] += z * W[(long)j * C + c];
        }
        best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```