```hypothesis
Family: label-reslog — a residual-statistics logistic detector for fixed-length signal windows.
Idea: anomaly windows here are local events (spike, level shift, frequency change), so instead of
learning per-byte weights, compute cheap per-window statistics of the residual against a running
median filter: top-2 |residual|/robust-scale, max residual jump, best two-mean split of the
median-cleaned signal, residual kurtosis, and half/quarter zero-crossing and half high-frequency
energy asymmetries. A logistic head over these 8 standardized features (trained by deterministic
full-batch gradient descent, threshold tuned on the card's tuning split) should separate spike and
level-shift anomalies almost perfectly and catch many frequency changes, beating table-linear,
at ~2-3k instructions per item (one median filter + O(64) scans). A negative result: if dev
accuracy <= label-linear's or the tuned threshold does not transfer (tuning accuracy far above
dev), the residual statistics are not capturing the injected anomaly types and the family fails.
```
```python
"""label-reslog: residual-statistics logistic detector for 64-byte signal windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features per window (bytes decoded x = b*8/255 - 4): residual r = x - median-filter(x, w=5);
robust scale s = 1.4826*median|r|; f = [max|r|/s, 2nd max|r|/s, max|diff r|/s,
max_t |mean xc[:t]-mean xc[t:]|/s (xc = median + clip(r,+-4s)), kurtosis(r)-3,
|zc(2nd half)-zc(1st half)|/32, (max-min zc over 4 segments)/16, |log(E_hi 2nd half/E_hi 1st half)|].
Logistic on standardized features, full-batch GD, L2 1e-3, 6000 iters, lr 0.5.
Threshold picked on tuning split (last 20% of train.in, file order), then retrain on all rows.
Weights: int32 magic, d, F; float32 mu[F], sd[F], w[F], bias, threshold."""
import json, os, struct, sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np

MAGIC, D, EPS = 0x52464C31, 64, 1e-9
LR, L2, ITERS = 0.5, 1e-3, 6000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = X.astype(np.float64)
    n, d = X.shape
    idx = np.arange(d)
    P = np.empty((n, d, 5))
    for j in range(5):
        P[:, :, j] = X[:, np.clip(idx + j - 2, 0, d - 1)]
    med = np.median(P, axis=2)
    r = X - med
    a = np.abs(r)
    s = 1.4826 * np.median(a, axis=1) + EPS
    part = np.partition(a, -2, axis=1)
    g1 = part[:, -1] / s
    g2 = part[:, -2] / s
    g3 = np.abs(np.diff(r, axis=1)).max(axis=1) / s
    rc = np.clip(r, -4 * s[:, None], 4 * s[:, None])
    xc = med + rc
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(xc, axis=1)], axis=1)
    tot = cs[:, -1:]
    ts = np.arange(12, 53)
    f_lvl = np.abs(cs[:, ts] / ts - (tot - cs[:, ts]) / (d - ts)).max(axis=1) / s
    m = r.mean(axis=1, keepdims=True)
    v = r.var(axis=1) + EPS
    f_kurt = ((r - m) ** 4).mean(axis=1) / (v * v) - 3.0
    xcm = xc - xc.mean(axis=1, keepdims=True)

    def zc(A):
        return (A[:, 1:] * A[:, :-1] < 0).sum(axis=1).astype(np.float64)

    f_zc = np.abs(zc(xcm[:, 32:]) - zc(xcm[:, :32])) / 32.0
    seg = np.stack([zc(xcm[:, 0:16]), zc(xcm[:, 16:32]), zc(xcm[:, 32:48]), zc(xcm[:, 48:64])], axis=1)
    f_zc4 = (seg.max(axis=1) - seg.min(axis=1)) / 16.0
    dd = np.diff(xc, axis=1)
    e1 = (dd[:, :31] ** 2).mean(axis=1)
    e2 = (dd[:, 32:] ** 2).mean(axis=1)
    f_e = np.abs(np.log((e2 + EPS) / (e1 + EPS)))
    return np.stack([g1, g2, g3, f_lvl, f_kurt, f_zc, f_zc4, f_e], axis=1)


def fit(F, y):
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd = np.where(sd < EPS, 1.0, sd)
    Z = (F - mu) / sd
    Zb = np.concatenate([Z, np.ones((len(Z), 1))], axis=1)
    w = np.zeros(Zb.shape[1])
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-Zb @ w))
        g = Zb.T @ (p - y) / len(y)
        g[:-1] += L2 * w[:-1]
        w -= LR * g
    return mu, sd, w[:-1], w[-1]


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = len(y)
    ntr = n - n // 5
    mu, sd, w, b = fit(feats(X[:ntr]), y[:ntr])
    p = 1.0 / (1.0 + np.exp(-(((feats(X[ntr:]) - mu) / sd) @ w + b)))
    grid = np.round(np.arange(5, 96, 0.5) / 100.0, 4)
    acc = ((p[None, :] >= grid[:, None]) == (y[ntr:] > 0)[None, :]).mean(axis=1)
    tied = np.where(acc == acc.max())[0]
    thr = float(grid[tied[len(tied) // 2]])
    mu, sd, w, b = fit(feats(X), y)
    out = struct.pack("<3i", MAGIC, D, len(w))
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes() + w.astype("<f4").tobytes()
    out += struct.pack("<2f", b, thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-reslog infer: ./infer weights.bin in.rec N
 * Recomputes the 8 residual features per 64-byte window and thresholds a logistic score.
 * Weights: int32 magic 0x52464C31, d (=64), F; float32 mu[F], sd[F], w[F], bias, threshold. */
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

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

static int zc_count(const double *x, const double mean, int lo, int hi) {
    int c = 0;
    double prev = x[lo] - mean;
    for (int i = lo + 1; i < hi; i++) {
        double cur = x[i] - mean;
        if (prev * cur < 0) c++;
        prev = cur;
    }
    return c;
}

static void features(const unsigned char *b, double *f) {
    double x[64], med[64], r[64], a[64], tmp[64], xc[64];
    for (int i = 0; i < 64; i++) x[i] = b[i] * (8.0 / 255.0) - 4.0;
    for (int i = 0; i < 64; i++) {
        double w[5];
        int c = 0;
        for (int j = i - 2; j <= i + 2; j++) {
            int jj = j < 0 ? 0 : (j > 63 ? 63 : j);
            w[c++] = x[jj];
        }
        for (int u = 1; u < 5; u++) {
            double v = w[u];
            int t = u - 1;
            while (t >= 0 && w[t] > v) { w[t + 1] = w[t]; t--; }
            w[t + 1] = v;
        }
        med[i] = w[2];
    }
    for (int i = 0; i < 64; i++) { r[i] = x[i] - med[i]; a[i] = fabs(r[i]); tmp[i] = a[i]; }
    qsort(tmp, 64, sizeof(double), cmp_dbl);
    double s = 1.4826 * 0.5 * (tmp[31] + tmp[32]) + 1e-9;
    double m1 = 0, m2 = 0;
    for (int i = 0; i < 64; i++) {
        if (a[i] > m1) { m2 = m1; m1 = a[i]; }
        else if (a[i] > m2) m2 = a[i];
    }
    f[0] = m1 / s;
    f[1] = m2 / s;
    double g3 = 0;
    for (int i = 1; i < 64; i++) {
        double d = fabs(r[i] - r[i - 1]);
        if (d > g3) g3 = d;
    }
    f[2] = g3 / s;
    for (int i = 0; i < 64; i++) {
        double rr = r[i] < -4 * s ? -4 * s : (r[i] > 4 * s ? 4 * s : r[i]);
        xc[i] = med[i] + rr;
    }
    double cs[65];
    cs[0] = 0;
    for (int i = 0; i < 64; i++) cs[i + 1] = cs[i] + xc[i];
    double tot = cs[64], fl = 0;
    for (int t = 12; t <= 52; t++) {
        double d = fabs(cs[t] / t - (tot - cs[t]) / (64 - t));
        if (d > fl) fl = d;
    }
    f[3] = fl / s;
    double mr = 0, vr = 0, k4 = 0;
    for (int i = 0; i < 64; i++) mr += r[i];
    mr /= 64;
    for (int i = 0; i < 64; i++) vr += (r[i] - mr) * (r[i] - mr);
    vr = vr / 64 + 1e-9;
    for (int i = 0; i < 64; i++) k4 += (r[i] - mr) * (r[i] - mr) * (r[i] - mr) * (r[i] - mr);
    f[4] = (k4 / 64) / (vr * vr) - 3.0;
    double mx = 0;
    for (int i = 0; i < 64; i++) mx += xc[i];
    mx /= 64;
    int z1 = zc_count(xc, mx, 0, 32), z2 = zc_count(xc, mx, 32, 64);
    f[5] = fabs((double)(z2 - z1)) / 32.0;
    int q0 = zc_count(xc, mx, 0, 16), q1 = zc_count(xc, mx, 16, 32);
    int q2 = zc_count(xc, mx, 32, 48), q3 = zc_count(xc, mx, 48, 64);
    int qmax = q0, qmin = q0;
    if (q1 > qmax) qmax = q1;
    if (q2 > qmax) qmax = q2;
    if (q3 > qmax) qmax = q3;
    if (q1 < qmin) qmin = q1;
    if (q2 < qmin) qmin = q2;
    if (q3 < qmin) qmin = q3;
    f[6] = (double)(qmax - qmin) / 16.0;
    double e1 = 0, e2 = 0;
    for (int i = 0; i < 31; i++) { double d = xc[i + 1] - xc[i]; e1 += d * d; }
    for (int i = 32; i < 63; i++) { double d = xc[i + 1] - xc[i]; e2 += d * d; }
    e1 /= 31; e2 /= 31;
    f[7] = fabs(log((e2 + 1e-9) / (e1 + 1e-9)));
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]);
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, F;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4);
    if (magic != 0x52464C31 || d != 64 || F != 8) { fprintf(stderr, "bad weights header\n"); return 3; }
    if (nw != 12 + 4L * (3 * F + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12), *sd = mu + F, *w = sd + F;
    float bias, thr;
    memcpy(&bias, wb + 12 + 4L * 3 * F, 4);
    memcpy(&thr, wb + 12 + 4L * (3 * F + 1), 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    long pos = 0;
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double f[8], z = bias;
        features(x + pos + 4, f);
        pos += 4 + k;
        for (int j = 0; j < F; j++) z += w[j] * (f[j] - mu[j]) / sd[j];
        double p = 1.0 / (1.0 + exp(-z));
        unsigned char out = p >= (double)thr ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```