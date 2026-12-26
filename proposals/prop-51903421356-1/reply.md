```hypothesis
Family: label-resid — a hand-crafted "residual statistics" model for fixed-length signal windows. Each 64-sample window is decoded to floats, detrended by least-squares line, and reduced to 10 anomaly-sensitive features: max robust deviation (MAD-scaled), counts of >3-sigma outliers on each side, half-mean and max-split mean difference (level shift), half-std difference, zero-crossing-rate range over quarters (frequency change), lag-1 autocorrelation difference between halves, L1 distance between normalized Goertzel periodograms of the two halves, and max first difference. A deterministic logistic regression (full-batch Adam, fixed seeds, class-weighted for the 10% anomaly rate) is trained on these features. The injected anomalies (±8 sd spikes, +6 sd shifts, frequency changes) map directly onto these statistics, so a 10-feature linear model should generalize better than 64*256 learned byte tables at a fraction of the parameters. Cost per item is ~a few hundred ns in C (sorting 64 doubles dominates). Failure mode: if the sinusoid phase/amplitude variation makes the residual features noisier than raw bytes, dev accuracy will fall below label-linear and the family should be dropped.
```

```python
"""label-resid: residual-statistics logistic model for fixed-size byte signal windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: no RNG, single thread)
Features per 64-byte window: line-detrended residuals scored by robust (MAD) scale, split-mean/level,
zero-crossing-rate, lag-1 autocorrelation and Goertzel periodogram contrasts. Weights file:
int32 magic 0x31445352 ('RSD1'), int32 d, int32 C; float32 mu[d], sd[d], W[d][C], b[C]."""
import json, struct, sys

import numpy as np

D = 10
WPOS, L2, LR, ITERS = 4.0, 1e-3, 0.05, 3000
MAGIC = 0x31445352


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Xb):
    n = Xb.shape[0]
    x = Xb.astype(np.float64) * 8.0 / 255.0 - 4.0
    t = np.arange(64.0)
    tm, tv = 31.5, ((t - 31.5) ** 2).sum()
    xm = x.mean(1, keepdims=True)
    sl = ((t - tm) * (x - xm)).sum(1) / tv
    r = x - (xm + sl[:, None] * (t - tm))
    med = np.median(r, axis=1, keepdims=True)
    mad = np.median(np.abs(r - med), axis=1, keepdims=True)
    rsd = np.maximum(1.4826 * mad, 1e-3)
    dev = np.abs(r - med)
    f0 = dev.max(1) / rsd[:, 0]
    f1 = (r > med + 3 * rsd).sum(1).astype(np.float64)
    f2 = (r < med - 3 * rsd).sum(1).astype(np.float64)
    m1, m2 = x[:, :32].mean(1), x[:, 32:].mean(1)
    f3 = np.abs(m1 - m2) / rsd[:, 0]
    cs = np.cumsum(x, axis=1)
    tot = cs[:, -1:]
    s = np.arange(8, 57)
    left = cs[:, s - 1] / s
    right = (tot - cs[:, s - 1]) / (64 - s)
    f4 = np.abs(left - right).max(1) / rsd[:, 0]
    s1, s2 = x[:, :32].std(1), x[:, 32:].std(1)
    f5 = np.abs(s1 - s2) / rsd[:, 0]
    sg = np.sign(r)
    ds = (sg[:, 1:] != sg[:, :-1]).astype(np.float64)
    qc = np.stack([ds[:, a:a + 15].sum(1) for a in (0, 15, 30, 45)], axis=1)
    f6 = qc.max(1) - qc.min(1)
    den = np.maximum((r * r).sum(1), 1e-9)
    ac1 = (r[:, 1:32] * r[:, 0:31]).sum(1) / den
    ac2 = (r[:, 33:] * r[:, 32:63]).sum(1) / den
    f7 = np.abs(ac1 - ac2)
    i = np.arange(32.0)
    ang = 2 * np.pi * np.outer(np.arange(1, 9), i) / 32.0
    Ctab, Stab = np.cos(ang), np.sin(ang)
    p1 = (x[:, :32] @ Ctab.T) ** 2 + (x[:, :32] @ Stab.T) ** 2
    p2 = (x[:, 32:] @ Ctab.T) ** 2 + (x[:, 32:] @ Stab.T) ** 2
    p1 = p1 / np.maximum(p1.sum(1, keepdims=True), 1e-12)
    p2 = p2 / np.maximum(p2.sum(1, keepdims=True), 1e-12)
    f8 = 0.5 * np.abs(p1 - p2).sum(1)
    f9 = np.abs(np.diff(x, axis=1)).max(1) / rsd[:, 0]
    return np.column_stack([f0, f1, f2, f3, f4, f5, f6, f7, f8, f9])


def main():
    json.load(open(sys.argv[1]))
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    F = features(Xb)
    mu, sd = F.mean(0), F.std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Z = (F - mu) / sd
    n = len(y)
    sw = np.where(y == 1, WPOS, 1.0)
    sw /= sw.sum()
    Y = np.eye(C)[y]
    W = np.zeros((D, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for it in range(1, ITERS + 1):
        S = Z @ W + b
        S -= S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) * sw[:, None]
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** it)) / (np.sqrt(vW / (1 - 0.999 ** it)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** it)) / (np.sqrt(vb / (1 - 0.999 ** it)) + 1e-8)
    out = struct.pack("<3i", MAGIC, D, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N
 * Recomputes the 10 residual-statistics features per 64-byte window and applies the stored
 * softmax linear model. Weights: int32 magic 0x31445352, int32 d, int32 C,
 * float32 mu[d], sd[d], W[d][C], b[C]. Output: one byte per record (argmax class, first wins). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double median64(const double *v) {
    double t[64];
    memcpy(t, v, sizeof t);
    qsort(t, 64, sizeof(double), cmpd);
    return (t[31] + t[32]) / 2.0;
}

static void features(const unsigned char *buf, double *f) {
    double x[64], r[64], tmp[64];
    for (int i = 0; i < 64; i++) x[i] = buf[i] * 8.0 / 255.0 - 4.0;
    const double tm = 31.5, tv = 20832.0;
    double xm = 0.0;
    for (int i = 0; i < 64; i++) xm += x[i];
    xm /= 64.0;
    double num = 0.0;
    for (int i = 0; i < 64; i++) num += (i - tm) * (x[i] - xm);
    double sl = num / tv;
    for (int i = 0; i < 64; i++) r[i] = x[i] - (xm + sl * (i - tm));
    double med = median64(r);
    for (int i = 0; i < 64; i++) tmp[i] = fabs(r[i] - med);
    double mad = median64(tmp);
    double rsd = 1.4826 * mad;
    if (rsd < 1e-3) rsd = 1e-3;
    double maxdev = 0.0;
    int cpos = 0, cneg = 0;
    for (int i = 0; i < 64; i++) {
        double d = fabs(r[i] - med);
        if (d > maxdev) maxdev = d;
        if (r[i] > med + 3 * rsd) cpos++;
        if (r[i] < med - 3 * rsd) cneg++;
    }
    f[0] = maxdev / rsd; f[1] = (double)cpos; f[2] = (double)cneg;
    double m1 = 0.0, m2 = 0.0, v1 = 0.0, v2 = 0.0;
    for (int i = 0; i < 32; i++) { m1 += x[i]; m2 += x[32 + i]; }
    m1 /= 32.0; m2 /= 32.0;
    for (int i = 0; i < 32; i++) { v1 += (x[i] - m1) * (x[i] - m1); v2 += (x[32 + i] - m2) * (x[32 + i] - m2); }
    v1 = sqrt(v1 / 32.0); v2 = sqrt(v2 / 32.0);
    f[3] = fabs(m1 - m2) / rsd;
    double tot = 0.0, run = 0.0, best = 0.0;
    for (int i = 0; i < 64; i++) tot += x[i];
    for (int s = 8; s <= 56; s++) {
        run += x[s - 1];
        double lm = run / s, rm = (tot - run) / (64 - s);
        double d = fabs(lm - rm);
        if (d > best) best = d;
    }
    f[4] = best / rsd;
    f[5] = fabs(v1 - v2) / rsd;
    int qc[4] = {0, 0, 0, 0};
    for (int i = 0; i < 63; i++) {
        if ((r[i] > 0) != (r[i + 1] > 0)) qc[i / 16 < 4 ? i / 16 : 3]++;
    }
    int qmax = qc[0], qmin = qc[0];
    for (int q = 1; q < 4; q++) {
        if (qc[q] > qmax) qmax = qc[q];
        if (qc[q] < qmin) qmin = qc[q];
    }
    f[6] = (double)(qmax - qmin);
    double n1 = 0.0, d1 = 0.0, n2 = 0.0, d2 = 0.0, dall = 0.0;
    for (int i = 0; i < 64; i++) dall += r[i] * r[i];
    for (int i = 0; i < 31; i++) { n1 += r[i] * r[i + 1]; n2 += r[32 + i] * r[33 + i]; }
    d1 = dall; d2 = dall;
    if (d1 < 1e-9) d1 = 1e-9;
    if (d2 < 1e-9) d2 = 1e-9;
    f[7] = fabs(n1 / d1 - n2 / d2);
    double p1[8] = {0}, p2[8] = {0}, s1 = 0.0, s2 = 0.0;
    for (int k = 1; k <= 8; k++) {
        double c1 = 0.0, sn1 = 0.0, c2 = 0.0, sn2 = 0.0;
        for (int i = 0; i < 32; i++) {
            double a = 2.0 * M_PI * k * i / 32.0, ca = cos(a), sa = sin(a);
            c1 += x[i] * ca; sn1 += x[i] * sa;
            c2 += x[32 + i] * ca; sn2 += x[32 + i] * sa;
        }
        p1[k - 1] = c1 * c1 + sn1 * sn1;
        p2[k - 1] = c2 * c2 + sn2 * sn2;
        s1 += p1[k - 1]; s2 += p2[k - 1];
    }
    if (s1 < 1e-12) s1 = 1e-12;
    if (s2 < 1e-12) s2 = 1e-12;
    double l1 = 0.0;
    for (int k = 0; k < 8; k++) l1 += fabs(p1[k] / s1 - p2[k] / s2);
    f[8] = 0.5 * l1;
    double md = 0.0;
    for (int i = 0; i < 63; i++) {
        double d = fabs(x[i + 1] - x[i]);
        if (d > md) md = d;
    }
    f[9] = md / rsd;
}

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, C;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (magic != 0x31445352 || d != 10 || C != 2 || d < 1 || C < 1 ||
        nw != 12 + 4L * (2L * d + (long)d * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12);
    const float *sd = mu + d;
    const float *W = sd + d;
    const float *b = W + (long)d * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * d);
    double *sc = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, f);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < d; j++) {
                double sdj = sd[j] > 0.0f ? (double)sd[j] : 1.0;
                s += (double)W[(long)j * C + c] * ((f[j] - (double)mu[j]) / sdj);
            }
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        fputc(best, stdout);
    }
    return 0;
}
```