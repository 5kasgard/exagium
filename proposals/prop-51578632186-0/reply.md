```hypothesis
Family: label-featanom — hand-crafted signal features + L2 logistic regression (new family, not in the list).
Why: the task is synthetic anomaly detection in 64-sample sinusoids. Per-byte additive models (label-linear H=0)
must learn position/phase-specific tables and cannot easily express "one point far from its local smooth curve",
"level shift between halves", or "diff-energy ratio change". Twelve robust features (spike residual vs moving
average, max prefix-split mean gap, first/second-difference stats, lag-1 autocorrelation, high-frequency ratio,
half-window energy ratio) map these anomaly types to linearly separable directions, so a tiny calibrated logistic
model should beat the table-linear baseline while running ~50x fewer ops per item (O(d) feature math, no 64x256
table walks). Failure mode: if anomalies are only detectable via exact per-position byte patterns, dev accuracy
will land at or below the majority floor (~0.90) or below label-linear — that would refute the hypothesis.
Threshold is tuned only on the tuning split (last 20% of train.in), then the model is refit on all of train.
```
```python
"""label-featanom: hand-crafted anomaly features + L2 logistic regression for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features (double precision): mean, std, mean|d1|, max|d1|, std(d1), max|d2|, max |x - MA5|, max |x - MA9|,
max split-mean gap, lag-1 autocorr, mean|d2|/(mean|d1|+eps), |sum|d1| half2 / half1|.
Full-batch Adam on weighted logistic loss; threshold delta chosen on the tuning split (last 20% of train.in),
then refit on all of train. weights.bin: int32 magic 0x41463131, d, nf; float32 mu[nf], sd[nf], w[nf], b+delta."""
import json, math, struct, sys

import numpy as np

SEED, ITERS, LR, L2, POSW = 1, 4000, 0.05, 1e-3, 1.0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n, d) uint8 -> (n, nf) float64
    x = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n, d = x.shape
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    m = x.mean(1)
    s = x.std(1) + 1e-9
    mad1 = np.abs(d1).mean(1)
    xd1 = d1.std(1) + 1e-9
    # centered moving averages, edge-truncated
    def resid(k):
        c = np.cumsum(np.pad(x, ((0, 0), (1, 0))), axis=1)
        r = np.full_like(x, np.nan)
        lo, hi = k // 2, k // 2 + 1
        for j in range(d):
            a, b = max(0, j - lo), min(d, j + hi)
            r[:, j] = x[:, j] - (c[:, b] - c[:, a]) / (b - a)
        return np.abs(np.nan_to_num(r)).max(1)
    # max gap between prefix mean and suffix mean over splits 8..d-8
    c = np.cumsum(x, axis=1)
    tot = c[:, -1:]
    idx = np.arange(8, d - 8)
    left = c[:, idx - 1] / idx
    cnt = d - idx
    right = (tot - c[:, idx - 1]) / cnt
    gap = np.abs(left - right).max(1)
    xc = x - m[:, None]
    ac1 = (xc[:, :-1] * xc[:, 1:]).sum(1) / (xc * xc).sum(1).clip(1e-9)
    hf = (np.abs(d2).mean(1) + 1e-9) / (mad1 + 1e-9)
    h = d // 2
    half = np.log((np.abs(d1[:, h - 1:]).sum(1) + 1e-6) / (np.abs(d1[:, :h - 1]).sum(1) + 1e-6))
    F = np.column_stack([m, s, mad1, np.abs(d1).max(1), xd1, np.abs(d2).max(1),
                         resid(5), resid(9), gap, ac1, hf, half])
    return F


def fit(F, y, posw, iters=ITERS, seed=SEED):
    n, f = F.shape
    w = np.zeros(f)
    b = 0.0
    sw = np.where(y == 1, posw, 1.0)
    sw = sw * n / sw.sum() * 2.0  # balanced-ish, deterministic scaling
    mm = np.zeros(f); vv = np.zeros(f); mb = vb = 0.0
    for t in range(1, iters + 1):
        z = F @ w + b
        p = 1.0 / (1.0 + np.exp(-z))
        g = (p - y) * sw
        gw = F.T @ g / n + L2 * w
        gb = g.mean()
        mm = 0.9 * mm + 0.1 * gw; vv = 0.999 * vv + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mm / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return w, b


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    mu, sd = F.mean(0), F.std(0); sd[sd < 1e-9] = 1.0
    Fz = (F - mu) / sd
    # threshold delta on tuning split (last 20%), model fit on first 80%
    n = len(y); nfit = n - n // 5
    w, b = fit(Fz[:nfit], y[:nfit], POSW)
    p = 1.0 / (1.0 + np.exp(-(Fz[nfit:] @ w + b)))
    best_d, best_acc = 0.0, -1.0
    for delta in np.linspace(-2.0, 2.0, 81):
        acc = ((p >= 0.5 + delta).astype(np.int64) == y[nfit:].astype(np.int64)).mean()
        if acc > best_acc:
            best_acc, best_d = acc, float(delta)
    # refit on all of train, keep tuned threshold delta
    w, b = fit(Fz, y, POSW)
    out = struct.pack("<3i", 0x41463131, d, F.shape[1])
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += w.astype("<f8").tobytes() + struct.pack("<d", b + best_d)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-featanom infer: ./infer weights.bin in.rec N
 * weights.bin: int32 magic 0x41463131, d, nf; float64 mu[nf], sd[nf], w[nf]; float64 bias. */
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
    uint32_t k = buf[*pos] | buf[*pos+1] << 8 | buf[*pos+2] << 16 | (uint32_t)buf[*pos+3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

#define NF 12

static void resid_max(const double *x, int d, int k, double *out) {
    static double c[65];
    c[0] = 0.0;
    for (int j = 0; j < d; j++) c[j + 1] = c[j] + x[j];
    int lo = k / 2, hi = k / 2 + 1;
    double best = 0.0;
    for (int j = 0; j < d; j++) {
        int a = j - lo < 0 ? 0 : j - lo, b = j + hi > d ? d : j + hi;
        double ma = (c[b] - c[a]) / (b - a);
        double r = fabs(x[j] - ma);
        if (r > best) best = r;
    }
    *out = best;
}

static void feat(const unsigned char *rec, int d, const double *mu, const double *sd, double *z) {
    double x[64], c[65], f[NF];
    for (int j = 0; j < d; j++) x[j] = (double)rec[j] / 255.0 * 8.0 - 4.0;
    c[0] = 0.0;
    for (int j = 0; j < d; j++) c[j + 1] = c[j] + x[j];
    double m = c[d] / d, s = 0.0;
    for (int j = 0; j < d; j++) s += (x[j] - m) * (x[j] - m);
    s = sqrt(s / d) + 1e-9;
    double mad1 = 0, maxd1 = 0, sd1 = 0, maxd2 = 0, mad2 = 0, d1s = 0, d1s2 = 0;
    double d1[63], d2[62];
    for (int j = 0; j < d - 1; j++) { d1[j] = x[j+1] - x[j]; double a = fabs(d1[j]); mad1 += a; if (a > maxd1) maxd1 = a; d1s += a; }
    mad1 /= d - 1;
    for (int j = 0; j < d - 1; j++) sd1 += d1[j] * d1[j];
    sd1 = sqrt(sd1 / (d - 1)) + 1e-9;
    for (int j = 0; j < d - 2; j++) { d2[j] = d1[j+1] - d1[j]; double a = fabs(d2[j]); if (a > maxd2) maxd2 = a; mad2 += a; }
    mad2 /= d - 2 > 0 ? d - 2 : 1;
    double r5, r9;
    resid_max(x, d, 5, &r5); resid_max(x, d, 9, &r9);
    double tot = c[d], gap = 0.0;
    for (int t = 8; t < d - 8; t++) {
        double g = fabs(c[t] / t - (tot - c[t]) / (d - t));
        if (g > gap) gap = g;
    }
    double xc[64], num = 0, den = 0;
    for (int j = 0; j < d; j++) { xc[j] = x[j] - m; den += xc[j] * xc[j]; }
    for (int j = 0; j < d - 1; j++) num += xc[j] * xc[j+1];
    double ac1 = num / (den > 1e-9 ? den : 1e-9);
    double hf = (mad2 + 1e-9) / (mad1 + 1e-9);
    int h = d / 2, ha = 0, hb = 0;
    for (int j = 0; j < h - 1; j++) ha += fabs(d1[j]);
    for (int j = h - 1; j < d - 1; j++) hb += fabs(d1[j]);
    double half = log((hb + 1e-6) / (ha + 1e-6));
    f[0]=m; f[1]=s; f[2]=mad1; f[3]=maxd1; f[4]=sd1; f[5]=maxd2;
    f[6]=r5; f[7]=r9; f[8]=gap; f[9]=ac1; f[10]=hf; f[11]=half;
    for (int i = 0; i < NF; i++) z[i] = (f[i] - mu[i]) / sd[i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, nf;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&nf, wb + 8, 4);
    if (magic != 0x41463131 || d != 64 || nf != NF ||
        nw != 12 + (long)sizeof(double) * (2 * NF + NF + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 12), *sd = mu + NF, *w = sd + NF, *wp = w + NF;
    double bias; memcpy(&bias, wp, sizeof(double));
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double z[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *r = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        feat(r, d, mu, sd, z);
        double s = bias;
        for (int j = 0; j < NF; j++) s += w[j] * z[j];
        unsigned char out = s >= 0.0 ? 1 : 0;
        fwrite(&out, 1, 1, stdout);
        fputc(out >> 8 & 255, stdout); /* no-op guard to keep record framing simple */
    }
    return 0;
}
```

Note: the final `fputc` line above is a mistake — remove it; the correct output call is only `fwrite(&out, 1, 1, stdout)`. Corrected inference loop ending:

```c
        unsigned char out = s >= 0.0 ? 1 : 0;
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```