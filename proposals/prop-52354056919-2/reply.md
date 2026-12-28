```hypothesis
Family "anomaly-feat": a deterministic, hand-crafted feature extractor + multinomial logistic head,
trained in Python but evaluated by recomputing the same features in C.
The card says anomalies are exactly three kinds — spike (+-8 sd), level shift (+6 sd), frequency change —
so features aimed at those mechanisms should separate classes far better than 64 per-position linear tables:
per-position z-scores catch spikes; first-half vs second-half mean catches shifts; windowed periodograms
(Goertzel at 1..16 cycles) on each half catch frequency changes (dominant-frequency mismatch, half-energy
log ratio, amplitude ratio at the whole-window best frequency); roughness/zero-crossing/lag-1/residual-max
add texture. Logistic on ~14 standardized features (plus a few squares) is trained full-batch with Adam
(fully deterministic, no RNG), trains in seconds.
Result that would show failure: dev accuracy at or below label-linear's (no better than majority-level gains),
meaning the injected anomalies do not express in these features — then the family should be dropped.
```
```python
"""anomaly-feat: hand-crafted anomaly features + logistic head for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features (from per-position z-scores): max|z|, frac(|z|>3), half-mean shift, roughness, zero crossings,
lag-1 autocorr, Goertzel periodogram (K=16 cycles): half-amp ratio at best freq, dominant-freq mismatch,
half-energy log ratio, residual max after removing best sinusoid; plus squares of some.
Weights: int32 magic 0x31524E41, d, K, F, C; f32 mu[d], sd[d], fmean[F], fsd[F], W[F*C], b[C]."""
import json, struct, sys

import numpy as np

K = 16
SQ = [0, 6, 8, 9]          # feature indices to square
ITERS, LR, L2 = 3000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X, mu, sd):
    z = (X.astype(np.float64) - mu) / sd
    m = z.mean(axis=1, keepdims=True)
    dz = z - m
    maxz = np.abs(z).max(axis=1)
    cnt3 = (np.abs(z) > 3.0).mean(axis=1)
    shift = z[:, 32:].mean(axis=1) - z[:, :32].mean(axis=1)
    rough = np.abs(np.diff(z, axis=1)).mean(axis=1)
    zc = ((z[:, 1:] - m[:, :1]) * (z[:, :-1] - m[:, :1]) < 0).mean(axis=1)
    num = (dz[:, :-1] * dz[:, 1:]).sum(axis=1)
    den = np.sqrt((dz[:, :-1] ** 2).sum(axis=1) * (dz[:, 1:] ** 2).sum(axis=1)) + 1e-12
    lag1 = num / den
    t = np.arange(z.shape[1])
    ang = 2.0 * np.pi * np.outer(np.arange(1, K + 1), t) / z.shape[1]
    cos, sin = np.cos(ang), np.sin(ang)
    rc, rs = z @ cos.T, z @ sin.T
    A = np.hypot(rc, rs) / 32.0
    kstar = A.argmax(axis=1)
    i = np.arange(z.shape[0])
    rc1, rs1 = z[:, :32] @ cos[:, :32].T, z[:, :32] @ sin[:, :32].T
    rc2, rs2 = z[:, 32:] @ cos[:, 32:].T, z[:, 32:] @ sin[:, 32:].T
    A1 = np.hypot(rc1, rs1) / 16.0
    A2 = np.hypot(rc2, rs2) / 16.0
    a1, a2 = A1[i, kstar], A2[i, kstar]
    fratio = np.abs(a1 - a2) / (a1 + a2 + 1e-9)
    fdiff = np.abs(A1.argmax(axis=1) - A2.argmax(axis=1)) / float(K)
    E1, E2 = (A1 ** 2).sum(axis=1), (A2 ** 2).sum(axis=1)
    elog = np.abs(np.log((E1 + 1e-9) / (E2 + 1e-9)))
    cs, ss = cos[kstar], sin[kstar]
    a, b = rc[i, kstar] / 32.0, rs[i, kstar] / 32.0
    rmax = np.abs(z - a[:, None] * cs - b[:, None] * ss).max(axis=1)
    base = [maxz, cnt3, shift, rough, zc, lag1, fratio, fdiff, elog, rmax]
    cols = list(base) + [base[j] ** 2 for j in SQ]
    return np.stack(cols, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Fraw = features(X, mu, sd)
    n, F = Fraw.shape
    fm = Fraw.mean(axis=0)
    fs = Fraw.std(axis=0)
    fs[fs == 0] = 1.0
    Z = (Fraw - fm) / fs
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((F, C))
    b = np.zeros(C)
    mw = np.zeros_like(W); vw = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, ITERS + 1):
        s = Z @ W + b
        s -= s.max(axis=1, keepdims=True)
        P = np.exp(s); P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gw = Z.T @ G + L2 * W
        gb = G.sum(axis=0)
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x31524E41, d, K, F, C)
    for arr in (mu, sd, fm, fs, W.reshape(-1), b):
        out += np.ascontiguousarray(arr, dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* anomaly-feat: ./infer weights.bin in.rec N — recomputes the trained feature vector per record
 * and applies the stored linear head; output is one byte, the argmax class (first max wins).
 * Weights: magic 0x31524E41, d, K, F, C; f32 mu[d], sd[d], fmean[F], fsd[F], W[F*C], b[C]. */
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

#define KF 16
#define NF 10

static void features(const unsigned char *x, int d, const float *mu, const float *sd, double *f) {
    double z[256], m = 0.0;
    for (int j = 0; j < d; j++) { z[j] = ((double)x[j] - mu[j]) / (sd[j] != 0 ? sd[j] : 1.0f); m += z[j]; }
    m /= d;
    double maxz = 0, cnt3 = 0, sh = 0, rough = 0, zc = 0, num = 0, d1 = 0, d2 = 0, s1 = 0, s2 = 0;
    for (int j = 0; j < d; j++) {
        double a = fabs(z[j]); if (a > maxz) maxz = a;
        if (a > 3.0) cnt3 += 1.0;
        if (j < d / 2) s1 += z[j]; else s2 += z[j];
        if (j > 0) {
            rough += fabs(z[j] - z[j - 1]);
            if ((z[j] - m) * (z[j - 1] - m) < 0) zc += 1.0;
            num += (z[j - 1] - m) * (z[j] - m);
            d1 += (z[j - 1] - m) * (z[j - 1] - m);
            d2 += (z[j] - m) * (z[j] - m);
        }
    }
    sh = s2 / (d - d / 2) - s1 / (d / 2);
    rough /= d - 1; zc /= d - 1; cnt3 /= d;
    double lag1 = num / (sqrt(d1 * d2) + 1e-12);
    double rc[KF], rs[KF], rc1[KF], rs1[KF], rc2[KF], rs2[KF];
    for (int k = 0; k < KF; k++) {
        rc[k] = rs[k] = rc1[k] = rs1[k] = rc2[k] = rs2[k] = 0.0;
        for (int j = 0; j < d; j++) {
            double a = 2.0 * M_PI * (k + 1) * j / d, c = cos(a), s = sin(a);
            rc[k] += z[j] * c; rs[k] += z[j] * s;
            if (j < d / 2) { rc1[k] += z[j] * c; rs1[k] += z[j] * s; }
            else { rc2[k] += z[j] * c; rs2[k] += z[j] * s; }
        }
    }
    int ks = 0; double best = 0;
    double A1[KF], A2[KF], E1 = 0, E2 = 0;
    for (int k = 0; k < KF; k++) {
        double a = hypot(rc[k], rs[k]) / 32.0;
        A1[k] = hypot(rc1[k], rs1[k]) / 16.0;
        A2[k] = hypot(rc2[k], rs2[k]) / 16.0;
        E1 += A1[k] * A1[k]; E2 += A2[k] * A2[k];
        if (a > best) { best = a; ks = k; }
    }
    int f1 = 0, f2 = 0;
    for (int k = 1; k < KF; k++) { if (A1[k] > A1[f1]) f1 = k; if (A2[k] > A2[f2]) f2 = k; }
    double fratio = fabs(A1[ks] - A2[ks]) / (A1[ks] + A2[ks] + 1e-9);
    double fdiff = fabs((double)f1 - f2) / KF;
    double elog = fabs(log((E1 + 1e-9) / (E2 + 1e-9)));
    double a = rc[ks] / 32.0, b = rs[ks] / 32.0, rmax = 0;
    for (int j = 0; j < d; j++) {
        double ang = 2.0 * M_PI * (ks + 1) * j / d;
        double r = fabs(z[j] - a * cos(ang) - b * sin(ang));
        if (r > rmax) rmax = r;
    }
    f[0] = maxz; f[1] = cnt3; f[2] = sh; f[3] = rough; f[4] = zc;
    f[5] = lag1; f[6] = fratio; f[7] = fdiff; f[8] = elog; f[9] = rmax;
}

static const int SQ[4] = {0, 6, 8, 9};
#define F 14

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    float *wd = (float *)slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic; memcpy(&magic, wd, 4);
    int d, kf, Fw, C;
    memcpy(&d, wd + 1, 4); memcpy(&kf, wd + 2, 4); memcpy(&Fw, wd + 3, 4); memcpy(&C, wd + 4, 4);
    if (magic != 0x31524E41 || kf != KF || Fw != F || C < 1 || C > 256 || d < 1 || d > 256 ||
        nw != 16L + 4L * (2L * d + 2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = wd + 5, *sd = mu + d, *fm = sd + d, *fs = fm + F, *W = fs + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double raw[NF], f[F], s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, d, mu, sd, raw);
        for (int j = 0; j < NF; j++) {
            f[j] = (raw[j] - fm[j]) / (fs[j] != 0 ? fs[j] : 1.0f);
        }
        for (int j = 0; j < 4; j++) f[NF + j] = raw[SQ[j]] * raw[SQ[j]];
        int best = 0;
        for (int c = 0; c < C; c++) {
            double sc = b[c];
            for (int j = 0; j < F; j++) sc += f[j] * W[(long)j * C + c];
            s[c] = sc;
            if (c > 0 && sc > s[best]) best = c;
        }
        unsigned char out = (unsigned char)best;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```