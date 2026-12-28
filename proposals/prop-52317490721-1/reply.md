```hypothesis
Family "feat-log2": hand-crafted statistical anomaly features (max jump, top-k jumps, best split-point mean shift, line-fit residuals, second-difference stats, half-window std and jump-energy asymmetry, zero-crossing asymmetry, kurtosis, outlier count) fed to a weighted logistic regression. The three anomaly types are exactly what these features measure: spikes → max/top-3 |Δ|, level shift → split-point mean difference, frequency change → Δ-statistics asymmetry and zero-crossing shift between halves. Unlike label-linear's 64×256 raw-byte table, this uses ~30 double ops per sample, so inference should be far cheaper than any point on the current front while accuracy should approach the 0.98 feature-based answers. Failure mode: if the quantized noise hides the shift/frequency cues, dev accuracy stays near the 0.905 majority floor and this family does not help.
```
```python
"""feat-log2: 18 hand-crafted anomaly statistics per 64-byte window + weighted logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, full-batch Adam, no RNG use)
Weights file: int32 magic 0x32474C46, int32 NF, int32 C; then NF+1 float64 (w in raw feature space, bias)."""
import json, struct, sys

import numpy as np

NF = 18
MAGIC = 0x32474C46
L = 64
LR, STEPS, L2 = 0.05, 1500, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(Y):
    n = Y.shape[0]
    mu = Y.mean(1, keepdims=True)
    yc = Y - mu
    var = (yc ** 2).mean(1)
    std = np.sqrt(var)
    d1 = np.diff(Y, axis=1)
    d2 = np.diff(d1, axis=1)
    a1 = np.abs(d1)
    stdd1 = np.sqrt((d1 ** 2).mean(1))
    stdd2 = np.sqrt((d2 ** 2).mean(1))
    maxd1 = a1.max(1)
    top3 = np.sort(a1, axis=1)[:, -3:].mean(1)
    pre = np.cumsum(Y, axis=1)
    tot = pre[:, -1]
    split = np.zeros(n)
    for t in range(8, 57):
        lm = pre[:, t - 1] / t
        rm = (tot - pre[:, t - 1]) / (L - t)
        split = np.maximum(split, np.abs(lm - rm))
    t = np.arange(L, dtype=np.float64)
    tc = t - t.mean()
    den = (tc ** 2).sum()
    slope = (yc @ tc) / den
    resid = Y - mu - slope[:, None] * tc
    rstd = np.sqrt((resid ** 2).mean(1))
    rmax = np.abs(resid).max(1)
    mad1 = a1.mean(1) / (std + 1e-9)
    maxd2 = np.abs(d2).max(1)
    ac1 = (d1[:, 1:] * d1[:, :-1]).sum(1) / (62.0 * (stdd1 ** 2 + 1e-9))
    m1 = Y[:, :32].mean(1, keepdims=True)
    m2 = Y[:, 32:].mean(1, keepdims=True)
    s1 = np.sqrt(((Y[:, :32] - m1) ** 2).mean(1))
    s2 = np.sqrt(((Y[:, 32:] - m2) ** 2).mean(1))
    varratio = np.abs(s1 / (s2 + 1e-12) - 1.0)
    cnt4 = (a1 > 4 * stdd1[:, None]).sum(1).astype(np.float64)
    med = np.median(Y, axis=1, keepdims=True)
    maxmed = np.abs(Y - med).max(1)
    ratio = (stdd1 ** 2) / (var + 1e-9)
    kurt = (yc ** 4).mean(1) / ((var + 1e-9) ** 2)
    pos = Y > mu
    cross = pos[:, 1:] != pos[:, :-1]
    zcdiff = np.abs(cross[:, :31].sum(1) - cross[:, 31:].sum(1)).astype(np.float64)
    ad1half = np.abs(a1[:, :32].mean(1) - a1[:, 32:].mean(1))
    return np.stack([std, maxd1, top3, stdd1, split, stdd2, rstd, rmax, mad1,
                     maxd2, ac1, varratio, cnt4, maxmed, ratio, kurt, zcdiff,
                     ad1half], axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, L)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = X.shape[0]
    Y = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    F = feats(Y)
    mu_f, sd_f = F.mean(0), F.std(0)
    sd_f = np.where(sd_f < 1e-12, 1.0, sd_f)
    Fs = (F - mu_f) / sd_f
    n_pos = max(y.sum(), 1.0)
    n_neg = n - y.sum()
    pw = n_neg / n_pos
    wgt = np.where(y > 0.5, pw, 1.0)
    w = np.zeros(NF)
    b = 0.0
    mw = np.zeros(NF); vw = np.zeros(NF)
    mb = vb = 0.0
    for t in range(1, STEPS + 1):
        z = np.clip(Fs @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        g = (p - y) * wgt / n
        gw = Fs.T @ g + L2 * w
        gb = g.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    w_raw = w / sd_f
    b_raw = b - (w * mu_f / sd_f).sum()
    out = struct.pack("<3i", MAGIC, NF, 2) + w_raw.astype("<f8").tobytes() + struct.pack("<d", b_raw)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* feat-log2 infer: ./infer weights.bin in.rec N
 * Recomputes the same 18 features (double precision) and thresholds a linear score.
 * Weights format: int32 magic 0x32474C46, int32 NF(=18), int32 C(=2), NF+1 float64. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define L 64
#define NF 18
#define MAGIC 0x32474C46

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
    return x < y ? -1 : (x > y ? 1 : 0);
}

static void feats(const double *y, double *f) {
    double mu = 0; for (int i = 0; i < L; i++) mu += y[i]; mu /= L;
    double var = 0; for (int i = 0; i < L; i++) { double c = y[i] - mu; var += c * c; } var /= L;
    double sd = sqrt(var);
    double d1[L - 1], a1[L - 1];
    double s1s = 0, maxd1 = 0, meana1 = 0;
    for (int i = 0; i < L - 1; i++) {
        d1[i] = y[i + 1] - y[i]; a1[i] = fabs(d1[i]);
        s1s += d1[i] * d1[i]; if (a1[i] > maxd1) maxd1 = a1[i]; meana1 += a1[i];
    }
    double stdd1 = sqrt(s1s / (L - 1)); meana1 /= (L - 1);
    double s2s = 0, maxd2 = 0;
    for (int i = 0; i < L - 2; i++) {
        double d = d1[i + 1] - d1[i]; s2s += d * d;
        if (fabs(d) > maxd2) maxd2 = fabs(d);
    }
    double stdd2 = sqrt(s2s / (L - 2));
    double sa[L - 1]; memcpy(sa, a1, sizeof sa); qsort(sa, L - 1, sizeof(double), cmpd);
    double top3 = (sa[L - 2] + sa[L - 3] + sa[L - 4]) / 3.0;
    double tot = 0; for (int i = 0; i < L; i++) tot += y[i];
    double pre = 0, split = 0;
    for (int t = 1; t < L; t++) {
        pre += y[t - 1];
        if (t >= 8 && t <= 56) {
            double lm = pre / t, rm = (tot - pre) / (L - t);
            double dd = fabs(lm - rm); if (dd > split) split = dd;
        }
    }
    double num = 0; for (int i = 0; i < L; i++) { double tc = i - 31.5; num += tc * (y[i] - mu); }
    double slope = num / 21840.0;
    double rs = 0, rmax = 0;
    for (int i = 0; i < L; i++) {
        double r = y[i] - mu - slope * (i - 31.5);
        rs += r * r; if (fabs(r) > rmax) rmax = fabs(r);
    }
    double rstd = sqrt(rs / L);
    double acs = 0; for (int i = 1; i < L - 1; i++) acs += d1[i] * d1[i - 1];
    double ac1 = acs / (62.0 * (stdd1 * stdd1 + 1e-9));
    double m1 = 0, m2 = 0;
    for (int i = 0; i < 32; i++) { m1 += y[i]; m2 += y[i + 32]; }
    m1 /= 32; m2 /= 32;
    double v1 = 0, v2 = 0;
    for (int i = 0; i < 32; i++) {
        double c1 = y[i] - m1, c2 = y[i + 32] - m2;
        v1 += c1 * c1; v2 += c2 * c2;
    }
    v1 /= 32; v2 /= 32;
    double varratio = fabs(sqrt(v1) / (sqrt(v2) + 1e-12) - 1.0);
    double cnt4 = 0; for (int i = 0; i < L - 1; i++) if (a1[i] > 4 * stdd1) cnt4 += 1.0;
    double sy[L]; memcpy(sy, y, L * sizeof(double)); qsort(sy, L, sizeof(double), cmpd);
    double med = (sy[31] + sy[32]) / 2.0;
    double maxmed = 0;
    for (int i = 0; i < L; i++) { double d = fabs(y[i] - med); if (d > maxmed) maxmed = d; }
    double ratio = (stdd1 * stdd1) / (var + 1e-9);
    double k4 = 0; for (int i = 0; i < L; i++) { double c = y[i] - mu; k4 += c * c * c * c; } k4 /= L;
    double kurt = k4 / ((var + 1e-9) * (var + 1e-9));
    int zc1 = 0, zc2 = 0, prev = (y[0] - mu) > 0;
    for (int i = 1; i < L; i++) {
        int p = (y[i] - mu) > 0;
        if (p != prev) { if (i < 32) zc1++; else zc2++; }
        prev = p;
    }
    double h1 = 0, h2 = 0;
    for (int i = 0; i < 32; i++) h1 += a1[i];
    for (int i = 32; i < L - 1; i++) h2 += a1[i];
    double ad1half = fabs(h1 / 32.0 - h2 / (double)(L - 1 - 32));
    f[0] = sd; f[1] = maxd1; f[2] = top3; f[3] = stdd1; f[4] = split; f[5] = stdd2;
    f[6] = rstd; f[7] = rmax; f[8] = meana1 / (sd + 1e-9); f[9] = maxd2; f[10] = ac1;
    f[11] = varratio; f[12] = cnt4; f[13] = maxmed; f[14] = ratio; f[15] = kurt;
    f[16] = (double)(zc1 > zc2 ? zc1 - zc2 : zc2 - zc1); f[17] = ad1half;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf, C;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (magic != MAGIC || nf != NF || C != 2 || nw != 12 + 8L * (nf + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    double w[NF], bias;
    memcpy(w, wb + 12, NF * sizeof(double));
    memcpy(&bias, wb + 12 + NF * sizeof(double), sizeof(double));
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }
        double y[L];
        for (int j = 0; j < L; j++) y[j] = xi[j] / 255.0 * 8.0 - 4.0;
        double f[NF];
        feats(y, f);
        double s = bias;
        for (int j = 0; j < NF; j++) s += w[j] * f[j];
        unsigned char out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```