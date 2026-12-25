```hypothesis
Family: label-featad — a small handcrafted-feature anomaly detector (logistic on ~8 structural features) for fixed-length windows.
Why: the anomalies are structural, not distributional — a single-sample spike dominates robust second differences, a level shift dominates a two-segment mean split, and a frequency change shows up in half-window lag-1 autocorrelation / zero-crossing counts. A per-byte linear table must learn these temporally from raw pixels; explicit features give a much larger margin per parameter, so a balanced logistic on them should beat label-linear on dev accuracy at far lower inference cost (a few hundred flops per item, no 64x256 tables).
Validation: weights are the feature standardization stats plus 8 logistic weights, bias, and a decision threshold tuned on the card's tuning split (last 20% of train.in by file order), then the model is retrained on all of train.
Falsification: if dev accuracy of this family is <= label-linear's on the same split, or the features do not separate the three anomaly types on the tuning split, the family does not work and should be dropped.
```

```python
"""label-featad: handcrafted structural features + balanced logistic regression for
anomaly windows (64-sample noisy sinusoids quantized to bytes).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features (in decoded x = byte/255*8-4 units):
 1 max|2nd diff| / robust sd of 2nd diff      (spike)
 2 max|2nd diff| raw                          (spike)
 3 max split-point two-mean gap / robust sd   (level shift)
 4 |mean(last 16) - mean(first 16)|           (level shift)
 5 |zero-crossings 2nd half - first half|     (frequency change)
 6 count |x - median| > 5 robust sd           (spike)
 7 |lag-1 autocorr 2nd half - first half|     (frequency change)
 8 |std(2nd diff, 2nd half) / std(2nd diff, 1st half)| (frequency change / roughness change)
Weights format: int32 magic 0x46454131, d, NF, 0; float32 w[NF], mu[NF], sd[NF], b, thr.
infer scores w . ((f - mu)/sd) + b and outputs 1 if score >= thr."""
import json, math, struct, sys

import numpy as np

SEED = 1
NF = 8
MAGIC = 0x46454131


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n, L = x.shape
    d2 = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]
    med = np.median(x, axis=1, keepdims=True)
    mad = np.median(np.abs(x - med), axis=1, keepdims=True)
    rsd = 1.4826 * mad + 1e-6
    med2 = np.median(d2, axis=1, keepdims=True)
    mad2 = np.median(np.abs(d2 - med2), axis=1, keepdims=True)
    sd2 = 1.4826 * mad2 + 1e-6
    ad2 = np.abs(d2)
    f1 = ad2.max(axis=1) / sd2[:, 0]
    f2 = ad2.max(axis=1)
    cs = np.cumsum(x, axis=1)
    tot = cs[:, -1]
    best = np.zeros(n)
    for k in range(8, L - 7):
        m1 = cs[:, k - 1] / k
        m2 = (tot - cs[:, k - 1]) / (L - k)
        best = np.maximum(best, np.abs(m1 - m2))
    f3 = best / rsd[:, 0]
    f4 = np.abs(x[:, -16:].mean(axis=1) - x[:, :16].mean(axis=1))
    xm = x - med
    zc1 = (xm[:, 1:33] * xm[:, :32] < 0).sum(axis=1).astype(np.float64)
    zc2 = (xm[:, 33:] * xm[:, 32:-1] < 0).sum(axis=1).astype(np.float64)
    f5 = np.abs(zc1 - zc2)
    f6 = (np.abs(x - med) > 5.0 * rsd).sum(axis=1).astype(np.float64)
    a, b = x[:, :32], x[:, 32:]
    a = a - a.mean(axis=1, keepdims=True)
    b = b - b.mean(axis=1, keepdims=True)
    r1 = (a[:, :-1] * a[:, 1:]).sum(axis=1) / ((a * a).sum(axis=1) + 1e-12)
    r2 = (b[:, :-1] * b[:, 1:]).sum(axis=1) / ((b * b).sum(axis=1) + 1e-12)
    f7 = np.abs(r1 - r2)
    s1 = d2[:, :31].std(axis=1)
    s2 = d2[:, 31:].std(axis=1)
    f8 = np.abs(s2 / (s1 + 1e-9))
    F = np.stack([f1, f2, f3, f4, f5, f6, f7, f8], axis=1)
    return np.clip(F, -1e6, 1e6)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    recs = records(sys.argv[2])
    keys = records(sys.argv[3])
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d)
    y = np.array([k[0] for k in keys], dtype=np.float64)
    n = len(y)
    F = feats(X)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    # balanced logistic regression, full-batch gradient descent (deterministic)
    n1 = y.sum()
    w1 = n / (2.0 * n1) if n1 > 0 else 1.0
    w0 = n / (2.0 * (n - n1)) if n1 < n else 1.0
    sw = np.where(y > 0.5, w1, w0)
    w = np.zeros(NF)
    b = 0.0
    lr, l2, iters = 0.5, 1e-3, 4000
    for _ in range(iters):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) * sw
        gw = Z.T @ g / n + l2 * w
        gb = g.mean()
        w -= lr * gw
        b -= lr * gb
    score = Z @ w + b
    # threshold tuned on the tuning split: last 20% of train rows, file order
    t0 = n - n // 5
    st, yt = score[t0:], y[t0:]
    order = np.argsort(st, kind="stable")
    ss, yy = st[order], yt[order]
    pos_correct = np.cumsum(yy)                # predicted 1 for score >= ss[i]
    neg_correct = (len(yy) - 1 - np.arange(len(yy))) - (np.cumsum(yy) - yy)
    acc = (pos_correct + neg_correct) / len(yy)
    bi = int(np.argmax(acc))                   # first max -> smallest threshold (stable argsort)
    thr = float(ss[bi]) - 1e-9
    out = struct.pack("<4i", MAGIC, d, NF, 0)
    out += w.astype("<f4").tobytes()
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += struct.pack("<ff", b, thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featad inference: ./infer weights.bin in.rec N
 * Recomputes the 8 structural features per 64-byte window and thresholds the
 * logistic score. Output: one byte per record (0 or 1). N = 0 is start-up only. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 8
#define MAGIC 0x46454131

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
    return x < y ? -1 : x > y ? 1 : 0;
}

static double median_of(double *v, int n) { /* sorts v in place */
    qsort(v, n, sizeof(double), cmpd);
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4];
    memcpy(hd, wb, 16);
    if (hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], nf = hd[2];
    if (nf != NF || d < 8 || nw != 16 + 4L * (3L * NF + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *w = (const float *)(wb + 16);
    const float *mu = w + NF, *sd = mu + NF;
    float bf, thrf;
    memcpy(&bf, sd + NF, 4);
    memcpy(&thrf, sd + NF + 1, 4);
    double b = bf, thr = thrf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *xs = malloc(sizeof(double) * d);
    double *d2 = malloc(sizeof(double) * d);
    double *tmp = malloc(sizeof(double) * d);
    unsigned char out = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int L = d, nd2 = L - 2;
        for (int j = 0; j < L; j++) xs[j] = xi[j] / 255.0 * 8.0 - 4.0;
        for (int j = 0; j < nd2; j++) d2[j] = xs[j + 2] - 2.0 * xs[j + 1] + xs[j];
        memcpy(tmp, xs, sizeof(double) * L);
        double med = median_of(tmp, L);
        for (int j = 0; j < L; j++) tmp[j] = fabs(xs[j] - med);
        double mad = median_of(tmp, L);
        double rsd = 1.4826 * mad + 1e-6;
        memcpy(tmp, d2, sizeof(double) * nd2);
        double med2 = median_of(tmp, nd2);
        for (int j = 0; j < nd2; j++) tmp[j] = fabs(d2[j] - med2);
        double sd2 = 1.4826 * median_of(tmp, nd2) + 1e-6;
        double mx = 0.0;
        for (int j = 0; j < nd2; j++) if (fabs(d2[j]) > mx) mx = fabs(d2[j]);
        double f1 = mx / sd2, f2 = mx;
        double tot = 0.0, cprev = 0.0, best = 0.0;
        for (int j = 0; j < L; j++) tot += xs[j];
        for (int kk = 8; kk <= L - 8; kk++) {
            double c = cprev + xs[kk - 1];
            double m1 = c / kk, m2 = (tot - c) / (L - kk);
            double g = fabs(m1 - m2);
            if (g > best) best = g;
            cprev = c;
        }
        double f3 = best / rsd;
        double m4 = 0.0, m5 = 0.0;
        for (int j = 0; j < 16; j++) m4 += xs[j];
        for (int j = L - 16; j < L; j++) m5 += xs[j];
        double f4 = fabs(m5 / 16.0 - m4 / 16.0);
        int zc1 = 0, zc2 = 0;
        for (int j = 0; j < 32; j++) if ((xs[j] - med) * (xs[j + 1] - med) < 0) zc1++;
        for (int j = 32; j < L - 1; j++) if ((xs[j] - med) * (xs[j + 1] - med) < 0) zc2++;
        double f5 = fabs((double)zc1 - (double)zc2);
        int oc = 0;
        for (int j = 0; j < L; j++) if (fabs(xs[j] - med) > 5.0 * rsd) oc++;
        double f6 = (double)oc;
        double sa = 0.0, sb = 0.0, ma = 0.0, mb = 0.0, ca = 0.0, cb = 0.0;
        for (int j = 0; j < 32; j++) ma += xs[j];
        for (int j = 32; j < L; j++) mb += xs[j];
        ma /= 32.0; mb /= 32.0;
        for (int j = 0; j < 31; j++) { ca += (xs[j] - ma) * (xs[j + 1] - ma); sa += (xs[j] - ma) * (xs[j] - ma); }
        ca += (xs[31] - ma) * 0.0; sa += (xs[31] - ma) * (xs[31] - ma);
        for (int j = 32; j < L - 1; j++) { cb += (xs[j] - mb) * (xs[j + 1] - mb); sb += (xs[j] - mb) * (xs[j] - mb); }
        sb += (xs[L - 1] - mb) * (xs[L - 1] - mb);
        double r1 = ca / (sa + 1e-12), r2 = cb / (sb + 1e-12);
        double f7 = fabs(r1 - r2);
        double q1 = 0.0, q2 = 0.0, m1d = 0.0, m2d = 0.0;
        for (int j = 0; j < 31; j++) m1d += d2[j];
        for (int j = 31; j < nd2; j++) m2d += d2[j];
        m1d /= 31.0; m2d /= 31.0;
        for (int j = 0; j < 31; j++) q1 += (d2[j] - m1d) * (d2[j] - m1d);
        for (int j = 31; j < nd2; j++) q2 += (d2[j] - m2d) * (d2[j] - m2d);
        double s1 = sqrt(q1 / 31.0), s2 = sqrt(q2 / 31.0);
        double f8 = fabs(s2 / (s1 + 1e-9));
        double f[NF] = {f1, f2, f3, f4, f5, f6, f7, f8};
        double s = b;
        for (int j = 0; j < NF; j++) s += w[j] * ((f[j] - mu[j]) / sd[j]);
        out = (s >= thr) ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    free(wb); free(x); free(xs); free(d2); free(tmp);
    return 0;
}
```