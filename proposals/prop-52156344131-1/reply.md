```hypothesis
Family: label-sigfeat — a small hand-crafted signal-feature model for anomaly windows. Each 64-byte window is
decoded to floats, then reduced to ~19 interpretable statistics: mean, std, first-half vs second-half mean gap
(level shift), std of first differences, max second difference and max |deviation from mean| (spike), range,
DFT magnitudes at frequencies k=1..6, half-window spectral differences at k=1..4 (frequency change), residual
std after removing the dominant sinusoid, and lag-1 autocorrelation. A z-scored multinomial logistic head
(full-batch Adam, no RNG, exactly deterministic) is trained on these. Anomaly types here are large-amplitude
global window properties, so a linear model on the right features should beat a linear model on raw per-byte
tables (label-linear), while inference stays O(d) per item — cheaper than any n-gram/kNN/GBDT family.
Failure mode: if dev accuracy of the feature model is <= label-linear's, the features are not capturing the
injected anomaly types and this family should be dropped.
```

```python
"""label-sigfeat: hand-crafted sinusoid-window features + logistic head for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG, single thread)
Features (float64, order fixed): mean, std, half-mean gap, diff std, max |2nd diff|, max |dev from mean|,
range, DFT magnitudes k=1..6, half-window DFT magnitude gaps k=1..4, residual std after dominant sinusoid,
lag-1 autocorrelation. Z-scored; softmax + full-batch Adam.
weights.bin: int32 magic 0x31465331, d, F, C; float64 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

EPOCHS, LR, L2 = 400, 0.05, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    D = X.shape[1]
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = len(v)
    t = np.arange(D)
    m = v.mean(1)
    sd = v.std(1)
    fh = v[:, D // 2:].mean(1) - v[:, :D // 2].mean(1)
    d1 = np.diff(v, axis=1)
    sdd = d1.std(1)
    sec = 2.0 * v[:, 1:-1] - v[:, :-2] - v[:, 2:]
    sp = np.abs(sec).max(1)
    maxdev = np.abs(v - m[:, None]).max(1)
    rng = v.max(1) - v.min(1)
    mags = np.empty((n, 6))
    for i, k in enumerate(range(1, 7)):
        ang = 2.0 * np.pi * k * t / D
        mags[:, i] = np.hypot(v @ np.cos(ang), v @ np.sin(ang)) / D
    th = np.arange(D // 2)
    hd = np.empty((n, 4))
    for i, k in enumerate(range(1, 5)):
        ang = 2.0 * np.pi * k * th / D
        c, s = np.cos(ang), np.sin(ang)
        m1 = np.hypot(v[:, :D // 2] @ c, v[:, :D // 2] @ s) / (D // 2)
        m2 = np.hypot(v[:, D // 2:] @ c, v[:, D // 2:] @ s) / (D // 2)
        hd[:, i] = m2 - m1
    kb = mags.argmax(1)
    res = np.empty(n)
    for i, k in enumerate(range(1, 7)):
        sel = kb == i
        if not sel.any():
            continue
        ang = 2.0 * np.pi * k * t / D
        c, s = np.cos(ang), np.sin(ang)
        a = (v[sel] @ c) / (D // 2)
        b = (v[sel] @ s) / (D // 2)
        r = v[sel] - (a[:, None] * c[None, :] + b[:, None] * s[None, :])
        res[sel] = r.std(1)
    acn = ((v[:, :-1] - m[:, None]) * (v[:, 1:] - m[:, None])).sum(1) / (D - 1)
    den = np.maximum(sd * sd, 1e-30)
    ac = np.where(sd > 0, acn / den, 0.0)
    return np.column_stack([m, sd, fh, sdd, sp, maxdev, rng, mags, hd, res, ac])


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    n, nf = F.shape
    mu = F.mean(0)
    sg = F.std(0)
    sg = np.where(sg < 1e-12, 1.0, sg)
    Z = (F - mu) / sg
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((nf, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, EPOCHS + 1):
        S = Z @ W + b
        S = S - S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x31465331, X.shape[1], nf, C)
    out += mu.astype("<f8").tobytes() + sg.astype("<f8").tobytes()
    out += W.astype("<f8").tobytes() + b.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigfeat: ./infer weights.bin in.rec N
 * weights.bin: int32 magic 0x31465331, d, F, C; float64 mu[F], sd[F], W[F][C], b[C].
 * Recomputes the same window features as train.py (double), z-scores, argmax (first max wins). */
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

static void features(const unsigned char *bb, int D, double *f) {
    double v[256];
    for (int j = 0; j < D; j++) v[j] = bb[j] * (8.0 / 255.0) - 4.0;
    double sum = 0.0;
    for (int j = 0; j < D; j++) sum += v[j];
    double m = sum / D;
    double sv = 0.0;
    for (int j = 0; j < D; j++) { double e = v[j] - m; sv += e * e; }
    double sd = sqrt(sv / D);
    double s1 = 0.0, s2 = 0.0;
    for (int j = 0; j < D / 2; j++) s1 += v[j];
    for (int j = D / 2; j < D; j++) s2 += v[j];
    double fh = s2 / (D / 2) - s1 / (D / 2);
    double d[256], dm = 0.0, dv = 0.0;
    for (int j = 0; j < D - 1; j++) { d[j] = v[j + 1] - v[j]; dm += d[j]; }
    dm /= (D - 1);
    for (int j = 0; j < D - 1; j++) { double e = d[j] - dm; dv += e * e; }
    double sdd = sqrt(dv / (D - 1));
    double sp = 0.0;
    for (int j = 1; j < D - 1; j++) {
        double s = fabs(2.0 * v[j] - v[j - 1] - v[j + 1]);
        if (s > sp) sp = s;
    }
    double mxdev = 0.0, mn = v[0], mx = v[0];
    for (int j = 0; j < D; j++) {
        double e = fabs(v[j] - m);
        if (e > mxdev) mxdev = e;
        if (v[j] < mn) mn = v[j];
        if (v[j] > mx) mx = v[j];
    }
    double rng = mx - mn;
    double mag[6];
    for (int k = 0; k < 6; k++) {
        double cs = 0.0, sn = 0.0;
        for (int j = 0; j < D; j++) {
            double ang = 2.0 * M_PI * (k + 1) * j / (double)D;
            cs += v[j] * cos(ang); sn += v[j] * sin(ang);
        }
        mag[k] = hypot(cs, sn) / D;
    }
    double hd[4];
    for (int k = 0; k < 4; k++) {
        double c1 = 0.0, s1n = 0.0, c2 = 0.0, s2n = 0.0;
        for (int j = 0; j < D / 2; j++) {
            double ang = 2.0 * M_PI * (k + 1) * j / (double)D;
            c1 += v[j] * cos(ang); s1n += v[j] * sin(ang);
        }
        for (int j = D / 2; j < D; j++) {
            double ang = 2.0 * M_PI * (k + 1) * j / (double)D;
            c2 += v[j] * cos(ang); s2n += v[j] * sin(ang);
        }
        hd[k] = hypot(c2, s2n) / (D / 2) - hypot(c1, s1n) / (D / 2);
    }
    int kbi = 0;
    for (int k = 1; k < 6; k++) if (mag[k] > mag[kbi]) kbi = k;
    double cs = 0.0, sn = 0.0;
    for (int j = 0; j < D; j++) {
        double ang = 2.0 * M_PI * (kbi + 1) * j / (double)D;
        cs += v[j] * cos(ang); sn += v[j] * sin(ang);
    }
    double r[256], rm = 0.0, rv = 0.0;
    for (int j = 0; j < D; j++) {
        double ang = 2.0 * M_PI * (kbi + 1) * j / (double)D;
        r[j] = v[j] - (cs / (D / 2)) * cos(ang) - (sn / (D / 2)) * sin(ang);
        rm += r[j];
    }
    rm /= D;
    for (int j = 0; j < D; j++) { double e = r[j] - rm; rv += e * e; }
    double res = sqrt(rv / D);
    double acn = 0.0;
    for (int j = 0; j < D - 1; j++) acn += (v[j] - m) * (v[j + 1] - m);
    acn /= (D - 1);
    double ac = sd > 0.0 ? acn / (sd * sd) : 0.0;
    f[0] = m; f[1] = sd; f[2] = fh; f[3] = sdd; f[4] = sp; f[5] = mxdev; f[6] = rng;
    for (int k = 0; k < 6; k++) f[7 + k] = mag[k];
    for (int k = 0; k < 4; k++) f[13 + k] = hd[k];
    f[17] = res; f[18] = ac;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4];
    memcpy(hd, wb, 16);
    if (hd[0] != 0x31465331) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d < 1 || d > 256 || F != 19 || C < 1 || C > 256 ||
        nw != 16 + 8L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 16);
    const double *sg = mu + F;
    const double *W = sg + F;
    const double *bias = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *feat = malloc(sizeof(double) * F);
    double *z = malloc(sizeof(double) * F);
    double *s = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, d, feat);
        for (int j = 0; j < F; j++) {
            double g = sg[j] > 0.0 ? sg[j] : 1.0;
            z[j] = (feat[j] - mu[j]) / g;
        }
        for (int c = 0; c < C; c++) {
            double acc = bias[c];
            for (int j = 0; j < F; j++) acc += W[(long)j * C + c] * z[j];
            s[c] = acc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```