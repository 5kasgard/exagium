```hypothesis
Family: label-featlog — logistic regression over 11 handcrafted robust window statistics
(mean, sd, first/second-half mean and sd gaps, max/mean |x - median|, max |diff|,
max |2nd diff|, lag-1 autocorrelation, range, |sd(diffs2)-sd(diffs1)|), computed in C at
inference from raw bytes. The three injected anomaly types map directly onto these
statistics: spikes -> max |x - median| / max |2nd diff|; level shifts -> half-mean gap;
frequency changes -> autocorrelation and diff-sd gap. A class-weighted, L2-regularised
linear model on these ~64-to-11 features should match or beat the d=64 table-linear
baseline while running far cheaper per item (O(d) feature pass, 11-dim dot product,
no 64x256 table lookups). Failure mode: if anomalies are subtle phase/amplitude changes
not captured by these statistics, dev accuracy will fall below label-linear; in that
case this family should be rejected.
```

```python
"""label-featlog: class-weighted logistic regression on 11 robust window statistics for
fixed-size byte label tasks. Anomaly types (spike / level shift / frequency change) map
onto max |x-median|, half-mean gap, and autocorrelation / diff-sd features.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, stdlib+numpy)
Weights: int32 magic 0x46544C31, K, C, 0; float32 mu[K], sd[K], W[K][C], b[C]."""
import json
import struct
import sys

import numpy as np

SEED, STEPS, LR, L2 = 1, 4000, 0.05, 1e-3
MAGIC = 0x46544C31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def safe_std(v):
    return v.std() if v.size > 0 else 0.0


def feats(X):
    """X: float64 (n, d) of raw byte values -> (n, 11) features.
    Order must match infer.c exactly."""
    n, d = X.shape
    m = X.mean(1)
    s = X.std(1)
    out = [m, s]
    if d >= 2:
        h = d // 2
        m1 = X[:, :h].mean(1) if h > 0 else np.zeros(n)
        m2 = X[:, h:].mean(1) if h > 0 else np.zeros(n)
        out.append(np.abs(m2 - m1))
        s1 = np.array([safe_std(X[i, :h]) for i in range(n)])
        s2 = np.array([safe_std(X[i, h:]) for i in range(n)])
        out.append(np.abs(s2 - s1))
    else:
        out += [np.zeros(n), np.zeros(n)]
    med = np.median(X, axis=1)
    dev = np.abs(X - med[:, None])
    out.append(dev.max(1))
    out.append(dev.mean(1))
    if d >= 2:
        d1 = np.diff(X, axis=1)
        out.append(np.abs(d1).max(1))
    else:
        out.append(np.zeros(n))
    if d >= 3:
        d2 = np.diff(X, 2, axis=1)
        out.append(np.abs(d2).max(1))
    else:
        out.append(np.zeros(n))
    if d >= 2 and s.max() > 0:
        xm = X - m[:, None]
        num = (xm[:, :-1] * xm[:, 1:]).sum(1)
        den = np.maximum(X.var(1) * d, 1e-12)
        out.append(num / den)
    else:
        out.append(np.zeros(n))
    out.append(X.max(1) - X.min(1))
    if d >= 4:
        d1 = np.diff(X, axis=1)
        hh = d1.shape[1] // 2
        sd1 = np.array([safe_std(d1[i, :hh]) for i in range(n)])
        sd2 = np.array([safe_std(d1[i, hh:]) for i in range(n)])
        out.append(np.abs(sd2 - sd1))
    else:
        out.append(np.zeros(n))
    return np.stack(out, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    F = feats(X.astype(np.float64))
    K = F.shape[1]
    mu = F.mean(0)
    sd = F.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Z = (F - mu) / sd
    # binary sigmoid head, exported as a 2-class softmax (scores s0 = -z, s1 = z)
    if C == 2:
        yy = (y == 1).astype(np.float64)
        r = (n - yy.sum()) / max(yy.sum(), 1.0)          # class weight for positives
        cw = np.where(yy > 0.5, r, 1.0)
        cw /= cw.sum()
        w = np.zeros(K)
        b = 0.0
        mw = np.zeros(K); vw = np.zeros(K); mb = 0.0; vb = 0.0
        for t in range(1, STEPS + 1):
            p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
            e = cw * (p - yy)
            gw = Z.T @ e / n + L2 * w
            gb = e.sum() / n
            mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
            w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
        W = np.stack([-w, w], axis=1)
        bb = np.array([-b, b])
    else:
        # generic softmax fallback (weighted), same Adam scheme
        Y = np.eye(C)[y]
        cnt = Y.sum(0)
        cw = (n / np.maximum(cnt, 1.0))[y]
        cw /= cw.sum()
        W = np.zeros((K, C)); bb = np.zeros(C)
        mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros(C); vb = np.zeros(C)
        for t in range(1, STEPS + 1):
            S = Z @ W + bb
            S -= S.max(1, keepdims=True)
            P = np.exp(S); P /= P.sum(1, keepdims=True)
            E = (cw[:, None] * (P - Y))
            gW = Z.T @ E / n + L2 * W
            gb = E.sum(0) / n
            mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            bb -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, K, C, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + bb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlog: ./infer weights.bin in.rec N
 * Reads header (int32 magic 0x46544C31, K, C, 0), float32 mu[K], sd[K], W[K][C], b[C].
 * For each input record computes 11 robust window statistics (must match train.py),
 * z-scores them with mu/sd, scores each class, writes the argmax byte (first max wins). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x46544C31
#define KFEAT 11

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

static int cmp_uc(const void *a, const void *b) {
    unsigned char x = *(const unsigned char *)a, y = *(const unsigned char *)b;
    return (x > y) - (x < y);
}

static double half_std(const double *v, int n) {
    if (n <= 0) return 0.0;
    double m = 0.0; for (int i = 0; i < n; i++) m += v[i]; m /= n;
    double s = 0.0; for (int i = 0; i < n; i++) s += (v[i] - m) * (v[i] - m);
    return sqrt(s / n);
}

/* features in train.py order:
 * 0 mean, 1 std, 2 |mean2-mean1|, 3 |sd2-sd1|, 4 max|x-med|, 5 mean|x-med|,
 * 6 max|d1|, 7 max|d2|, 8 lag1 autocorr, 9 range, 10 |sd(d1hi)-sd(d1lo)| */
static void compute_feats(const unsigned char *x, int n, double *f) {
    for (int i = 0; i < KFEAT; i++) f[i] = 0.0;
    if (n < 1) return;
    double *v = malloc(sizeof(double) * (size_t)n);
    if (!v) { fprintf(stderr, "oom\n"); exit(3); }
    for (int i = 0; i < n; i++) v[i] = (double)x[i];
    double m = 0.0; for (int i = 0; i < n; i++) m += v[i]; m /= n;
    f[0] = m;
    double var = 0.0; for (int i = 0; i < n; i++) var += (v[i] - m) * (v[i] - m); var /= n;
    f[1] = sqrt(var);
    if (n >= 2) {
        int h = n / 2;
        double m1 = 0.0, m2 = 0.0;
        for (int i = 0; i < h; i++) m1 += v[i];
        for (int i = h; i < n; i++) m2 += v[i];
        m1 /= h; m2 /= (n - h);
        f[2] = fabs(m2 - m1);
        f[3] = fabs(half_std(v + h, n - h) - half_std(v, h));
    }
    unsigned char *tmp = malloc((size_t)n);
    if (!tmp) { fprintf(stderr, "oom\n"); exit(3); }
    memcpy(tmp, x, (size_t)n);
    qsort(tmp, (size_t)n, 1, cmp_uc);
    double med = (n & 1) ? (double)tmp[n / 2] : ((double)tmp[n / 2 - 1] + (double)tmp[n / 2]) / 2.0;
    free(tmp);
    double maxdev = 0.0, sumdev = 0.0;
    for (int i = 0; i < n; i++) {
        double a = fabs(v[i] - med);
        if (a > maxdev) maxdev = a;
        sumdev += a;
    }
    f[4] = maxdev; f[5] = sumdev / n;
    if (n >= 2) {
        int nd1 = n - 1;
        double *d1 = malloc(sizeof(double) * (size_t)nd1);
        if (!d1) { fprintf(stderr, "oom\n"); exit(3); }
        double mx = 0.0;
        for (int i = 0; i < nd1; i++) {
            d1[i] = v[i + 1] - v[i];
            if (fabs(d1[i]) > mx) mx = fabs(d1[i]);
        }
        f[6] = mx;
        int hh = nd1 / 2;
        f[10] = fabs(half_std(d1 + hh, nd1 - hh) - half_std(d1, hh));
        free(d1);
    }
    if (n >= 3) {
        double mx = 0.0;
        for (int i = 0; i + 2 < n; i++) {
            double d2 = fabs(v[i + 2] - 2.0 * v[i + 1] + v[i]);
            if (d2 > mx) mx = d2;
        }
        f[7] = mx;
    }
    if (n >= 2 && var > 1e-12) {
        double num = 0.0;
        for (int i = 0; i + 1 < n; i++) num += (v[i] - m) * (v[i + 1] - m);
        f[8] = num / (var * n);
    }
    double lo = v[0], hi = v[0];
    for (int i = 1; i < n; i++) {
        if (v[i] < lo) lo = v[i];
        if (v[i] > hi) hi = v[i];
    }
    f[9] = hi - lo;
    free(v);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int K = hd[1], C = hd[2];
    if (K != KFEAT || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * K + (long)K * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + K;
    const float *W = sd + K, *bb = W + (long)K * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[KFEAT], fz[KFEAT];
    float *s = malloc(sizeof(float) * (size_t)C);
    if (!s) { fprintf(stderr, "oom\n"); return 3; }
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        compute_feats(xi, (int)k, f);
        for (int j = 0; j < K; j++) {
            double d = (double)sd[j];
            fz[j] = d > 1e-12 ? (f[j] - (double)mu[j]) / d : 0.0;
        }
        for (int c = 0; c < C; c++) {
            double a = (double)bb[c];
            for (int j = 0; j < K; j++) a += (double)W[(long)j * C + c] * fz[j];
            s[c] = (float)a;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(s);
    return 0;
}
```