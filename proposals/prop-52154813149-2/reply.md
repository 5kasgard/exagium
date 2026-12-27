```hypothesis
Family: label-statfeat — a small hand-crafted statistical-feature detector (no per-byte lookup tables): each 64-byte window is decoded to floats and reduced to ~13 interpretable statistics (robust max deviation from median/MAD, best split-point mean shift, first-half vs second-half mean/variance/lag-1-autocorrelation/zero-crossing contrasts, line-fit residual, max second difference, max deviation from neighbor average, tail count), then a softmax logistic head is trained on these features.
Why: the three injected anomaly types (spike, level shift, frequency change) map almost one-to-one onto these statistics, so a linear head on them should separate the classes far better than a linear model on raw z-scored bytes, while inference is ~13 cheap passes over 64 bytes — comparable or cheaper per item than the table model.
Failure mode: if the dev accuracy does not exceed label-linear's (~90%) or the C feature code drifts from the Python one (mismatched medians/z-crossings), the hypothesis is wrong.
```


```python
"""label-statfeat: hand-crafted anomaly statistics + softmax logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
Features (double): window decoded x = b*8/255 - 4;
 f0 mean/2, f1 sd/2, f2 max|x-med|/(1.4826*MAD+eps), f3 (m2-m1)/sd, f4 max split-mean diff/sd,
 f5 max |line-fit residual|/sd, f6 max |2nd difference|/sd, f7 (zc1-zc2)/31, f8 log(v2/v1),
 f9 r1a-r1b (lag-1 autocorr per half), f10 mean|dx|/sd, f11 max |x[i]-(x[i-1]+x[i+1])/2|/sd,
 f12 count(|x-m|>3sd)/64.
Weights file: int32 magic 0x46545231, F, C; float32 W[F][C], b[C]; standardization baked in.
infer.c recomputes the identical features."""
import json, struct, sys

import numpy as np

MAGIC = 0x46545231
STEPS, LR, L2, POSW = 4000, 0.05, 1e-3, 2.0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = x.shape[0]
    F = np.empty((n, 13))
    m = x.mean(1)
    sd = x.std(1) + 1e-9
    xs = np.sort(x, axis=1)
    med = (xs[:, 31] + xs[:, 32]) / 2.0
    ad = np.sort(np.abs(x - med[:, None]), axis=1)
    mad = (ad[:, 31] + ad[:, 32]) / 2.0
    r = 1.4826 * mad + 1e-9
    t = np.arange(64.0)
    mt, vt = t.mean(), ((t - t.mean()) ** 2).sum()
    bsl = ((t - mt) * (x - m[:, None])).sum(1) / vt
    asl = m - bsl * mt
    resid = np.abs(x - (asl[:, None] + bsl[:, None] * t))
    d2 = np.abs(x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2])
    e = np.abs(x[:, 1:-1] - (x[:, :-2] + x[:, 2:]) / 2.0)
    m1, m2 = x[:, :32].mean(1), x[:, 32:].mean(1)
    v1, v2 = x[:, :32].var(1), x[:, 32:].var(1)
    zm = x > m[:, None]
    z1 = (zm[:, 1:32] != zm[:, 0:31]).sum(1).astype(np.float64)
    z2 = (zm[:, 33:64] != zm[:, 32:63]).sum(1).astype(np.float64)
    num1 = ((x[:, 0:31] - m1[:, None]) * (x[:, 1:32] - m1[:, None])).sum(1)
    num2 = ((x[:, 32:63] - m2[:, None]) * (x[:, 33:64] - m2[:, None])).sum(1)
    split = np.zeros(n)
    for s in (16, 32, 48):
        split = np.maximum(split, np.abs(x[:, s:].mean(1) - x[:, :s].mean(1)))
    F[:, 0] = m / 2.0
    F[:, 1] = sd / 2.0
    F[:, 2] = np.abs(x - med[:, None]).max(1) / r
    F[:, 3] = (m2 - m1) / sd
    F[:, 4] = split / sd
    F[:, 5] = resid.max(1) / sd
    F[:, 6] = d2.max(1) / sd
    F[:, 7] = (z1 - z2) / 31.0
    F[:, 8] = np.log((v2 + 1e-6) / (v1 + 1e-6))
    F[:, 9] = num1 / (31.0 * v1 + 1e-9) - num2 / (31.0 * v2 + 1e-9)
    F[:, 10] = np.abs(np.diff(x, axis=1)).mean(1) / sd
    F[:, 11] = e.max(1) / sd
    F[:, 12] = (np.abs(x - m[:, None]) > 3.0 * sd[:, None]).mean(1)
    return F


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    F = feats(X)
    n, nf = F.shape
    mu, s = F.mean(0), F.std(0)
    s[s == 0] = 1.0
    Z = ((F - mu) / s).astype(np.float64)
    W = np.zeros((nf, C))
    b = np.zeros(C)
    w = np.where(y == 1, POSW, 1.0)
    sw = w.sum()
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, STEPS + 1):
        S = Z @ W + b
        S -= S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        P[np.arange(n), y] -= w
        P /= sw
        gW = Z.T @ P + L2 * W
        gb = P.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    Wg = W / s[:, None]
    bg = b - (W * (mu / s)[:, None]).sum(0)
    out = struct.pack("<3i", MAGIC, nf, C) + Wg.astype("<f4").tobytes() + bg.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```


```c
/* label-statfeat: ./infer weights.bin in.rec N — recomputes the 13 anomaly statistics
 * per 64-byte window and applies a linear softmax head. Format: see train.py. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 13
#define MAGI 0x46545231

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

static void features(const unsigned char *bytes, double *F) {
    double x[64], xs[64], ad[64], srt[64];
    for (int i = 0; i < 64; i++) x[i] = bytes[i] * (8.0 / 255.0) - 4.0;
    double sum = 0.0, sq = 0.0;
    for (int i = 0; i < 64; i++) sum += x[i];
    double m = sum / 64.0;
    for (int i = 0; i < 64; i++) { double d = x[i] - m; sq += d * d; }
    double sd = sqrt(sq / 64.0) + 1e-9;
    memcpy(xs, x, sizeof xs); qsort(xs, 64, sizeof(double), cmpd);
    double med = (xs[31] + xs[32]) / 2.0;
    for (int i = 0; i < 64; i++) ad[i] = fabs(x[i] - med);
    memcpy(srt, ad, sizeof ad); qsort(srt, 64, sizeof(double), cmpd);
    double r = 1.4826 * (srt[31] + srt[32]) / 2.0 + 1e-9;
    double mxad = 0.0;
    for (int i = 0; i < 64; i++) if (ad[i] > mxad) mxad = ad[i];
    double t[64], mt = 0.0, vt = 0.0, cov = 0.0, bsl, asl, mxr = 0.0;
    for (int i = 0; i < 64; i++) t[i] = (double)i;
    for (int i = 0; i < 64; i++) mt += t[i];
    mt /= 64.0;
    for (int i = 0; i < 64; i++) { double d = t[i] - mt; vt += d * d; }
    for (int i = 0; i < 64; i++) cov += (t[i] - mt) * (x[i] - m);
    bsl = cov / vt; asl = m - bsl * mt;
    for (int i = 0; i < 64; i++) {
        double rr = fabs(x[i] - (asl + bsl * t[i]));
        if (rr > mxr) mxr = rr;
    }
    double mxd2 = 0.0, mxe = 0.0;
    for (int i = 0; i + 2 < 64; i++) {
        double d = fabs(x[i + 2] - 2.0 * x[i + 1] + x[i]);
        if (d > mxd2) mxd2 = d;
    }
    for (int i = 1; i + 1 < 64; i++) {
        double d = fabs(x[i] - (x[i - 1] + x[i + 1]) / 2.0);
        if (d > mxe) mxe = d;
    }
    double s1 = 0.0, s2 = 0.0, q1 = 0.0, q2 = 0.0;
    for (int i = 0; i < 32; i++) s1 += x[i];
    for (int i = 32; i < 64; i++) s2 += x[i];
    double m1 = s1 / 32.0, m2 = s2 / 32.0;
    for (int i = 0; i < 32; i++) { double d = x[i] - m1; q1 += d * d; }
    for (int i = 32; i < 64; i++) { double d = x[i] - m2; q2 += d * d; }
    double v1 = q1 / 32.0, v2 = q2 / 32.0;
    int z1 = 0, z2 = 0, tail = 0;
    for (int i = 1; i < 32; i++) if ((x[i] > m) != (x[i - 1] > m)) z1++;
    for (int i = 33; i < 64; i++) if ((x[i] > m) != (x[i - 1] > m)) z2++;
    double num1 = 0.0, num2 = 0.0;
    for (int i = 0; i < 31; i++) num1 += (x[i] - m1) * (x[i + 1] - m1);
    for (int i = 32; i < 63; i++) num2 += (x[i] - m2) * (x[i + 1] - m2);
    double split = 0.0;
    int ss[3] = {16, 32, 48};
    for (int k = 0; k < 3; k++) {
        int s = ss[k], a = 0, b = 0;
        for (int i = 0; i < s; i++) a += x[i];
        for (int i = s; i < 64; i++) b += x[i];
        double d = fabs(b / (double)(64 - s) - a / (double)s);
        if (d > split) split = d;
    }
    double dabs = 0.0;
    for (int i = 0; i + 1 < 64; i++) dabs += fabs(x[i + 1] - x[i]);
    for (int i = 0; i < 64; i++) if (fabs(x[i] - m) > 3.0 * sd) tail++;
    F[0] = m / 2.0;
    F[1] = sd / 2.0;
    F[2] = mxad / r;
    F[3] = (m2 - m1) / sd;
    F[4] = split / sd;
    F[5] = mxr / sd;
    F[6] = mxd2 / sd;
    F[7] = (double)(z1 - z2) / 31.0;
    F[8] = log((v2 + 1e-6) / (v1 + 1e-6));
    F[9] = num1 / (31.0 * v1 + 1e-9) - num2 / (31.0 * v2 + 1e-9);
    F[10] = (dabs / 63.0) / sd;
    F[11] = mxe / sd;
    F[12] = (double)tail / 64.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != (MAGI & 255) || wb[1] != (MAGI >> 8 & 255) ||
        wb[2] != (MAGI >> 16 & 255) || wb[3] != (MAGI >> 24 & 255)) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t C = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    if (F != NF || C != 2 || nw != 12 + 4L * ((long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(wb + 12), *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF], sc[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, f);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < NF; j++) s += (double)W[(long)j * C + c] * f[j];
            sc[c] = s;
        }
        unsigned char best = 0;
        if (sc[1] > sc[0]) best = 1;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```