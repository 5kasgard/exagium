```hypothesis
Family: label-anofeat — a small set of hand-crafted time-series anomaly features (max/mean/std of first
differences, half- and quarter-window mean shifts, max deviation from a 3-point median filter, zero-crossing
rate, high-frequency residual energy vs a 5-point moving average, max residual from a linear trend, excess
kurtosis) fed to a single L2-regularized logistic regression, with the decision threshold tuned on the card's
tuning split (last 20% of train.in by file order).
Why: the anomalies are structural (isolated spike, sustained level shift, frequency change), so nonlinear
summaries of the window separate them far better than a linear model on raw bytes; the base class ratio is
~0.9/0.1, so threshold tuning on the tuning split should recover most of the accuracy a plain 0.5 cutoff loses.
Cost: 11 features over 64 bytes, O(d) per item — far cheaper per item than label-linear's 64x256 table lookups.
Failure mode: if the injected anomalies are not captured by these statistics (e.g. subtle phase changes only),
dev accuracy will land at or below the majority floor / label-linear, refuting the hypothesis.
```

```python
"""label-anofeat: hand-crafted anomaly features + L2 logistic regression with tuned threshold.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (float64, on x = byte*8/255 - 4): [max|diff|, mean|diff|, std(diff), mean(2nd half)-mean(1st half),
mean(last q)-mean(first q), max|x - median3(x)|, zero-crossing rate, std(x-movavg5)/(std x+1e-9),
max|x-movavg5|, max|x - linear fit|, excess kurtosis]. Weights format: int32 magic 0x314C5644, nf, C, d;
float32 mu[nf], sd[nf], W[nf], b, logit-threshold."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 3e-3, 1e-4, 64, 300
MAGIC = 0x314C5644


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    n, L = X.shape
    d = np.diff(X, axis=1)
    ad = np.abs(d)
    m = X.mean(axis=1, keepdims=True)
    h, q = L // 2, L // 4
    a, b, c = X[:, :-2], X[:, 1:-1], X[:, 2:]
    med = np.maximum(np.minimum(a, b), np.minimum(np.maximum(a, b), c))
    xm = np.concatenate([X[:, :1], med, X[:, -1:]], axis=1)
    zc = ((X[:, 1:] - m) * (X[:, :-1] - m) < 0).mean(axis=1)
    Xp = np.concatenate([np.zeros((n, 2)), X, np.zeros((n, 2))], axis=1)
    S = np.concatenate([np.zeros((n, 1)), np.cumsum(Xp, axis=1)], axis=1)
    ma = (S[:, 5:L + 5] - S[:, 0:L]) * 0.2
    t = np.arange(L, dtype=np.float64)
    tc = t - t.mean()
    sl = ((X - m) * tc).sum(axis=1) / (tc * tc).sum()
    line = m + sl[:, None] * tc
    v = X.var(axis=1) + 1e-9
    kurt = ((X - m) ** 4).mean(axis=1) / (v * v) - 3.0
    return np.column_stack([
        ad.max(axis=1), ad.mean(axis=1), d.std(axis=1),
        X[:, h:].mean(axis=1) - X[:, :h].mean(axis=1),
        X[:, 3 * q:].mean(axis=1) - X[:, :q].mean(axis=1),
        np.abs(X - xm).max(axis=1), zc,
        (X - ma).std(axis=1) / (X.std(axis=1) + 1e-9),
        np.abs(X - ma).max(axis=1),
        np.abs(X - line).max(axis=1), kurt,
    ])


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X * (8.0 / 255.0) - 4.0)
    n, nf = F.shape
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (F - mu) / sd
    # decision threshold is chosen on the tuning split (last 20% of train.in, file order)
    ntr = n - n // 5
    Zt, yt = Z[ntr:], y[ntr:]
    w = np.zeros(nf); b = 0.0
    n1 = int((y == 1).sum())
    cw1 = (n - n1) / (2.0 * n1) if 0 < n1 < n else 1.0
    sw = np.where(y == 1, cw1, 1.0)
    mw = np.zeros(nf); vw = np.zeros(nf); mb = vb = 0.0
    rng = np.random.default_rng(SEED)
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            zz, yy, ww = Z[idx], y[idx], sw[idx]
            p = 1.0 / (1.0 + np.exp(-(zz @ w + b)))
            g = (p - yy) * ww / len(idx)
            gw = Z.T @ g if False else zz.T @ g  # zz.T @ g only over batch
            gw = zz.T @ g + L2 * w
            gb = g.sum()
            t += 1
            mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
            w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    st = Zt @ w + b
    lts = np.arange(-4.0, 4.0001, 0.01)
    accs = [((st > lt) == (yt == 1)).mean() for lt in lts]
    lt = float(lts[int(np.argmax(accs))])
    out = struct.pack("<4i", MAGIC, nf, C, d)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += w.astype("<f8").tobytes() + struct.pack("<2d", b, lt)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes the same 11 anomaly features as train.py (double precision) and thresholds one logistic score.
 * Weights: int32 magic 0x314C5644, nf, C, d; float64 mu[nf], sd[nf], W[nf], b, lt. Output: one byte per item. */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || wb[0] != 0x44 || wb[1] != 0x56 || wb[2] != 0x4C || wb[3] != 0x31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf, C, d;
    memcpy(&nf, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&d, wb + 12, 4);
    if (nf < 1 || nf > 1024 || C != 2 || d < 8 || nw != 16 + 8L * (3 * (long)nf + 2)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 16), *sd = mu + nf, *W = sd + nf;
    double bias, lt;
    memcpy(&bias, W + nf, sizeof(double)); memcpy(&lt, W + nf + 1, sizeof(double));
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *xs = malloc(sizeof(double) * d), *dm = malloc(sizeof(double) * (d > 1 ? d - 1 : 1));
    double *med = malloc(sizeof(double) * d), *ma = malloc(sizeof(double) * d);
    double *f = malloc(sizeof(double) * nf);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xs[j] = xi[j] * (8.0 / 255.0) - 4.0;
        double m = 0.0; for (int j = 0; j < d; j++) m += xs[j]; m /= d;
        double am = 0.0; for (int j = 0; j < d; j++) am += (xs[j] - m) * (xs[j] - m); am /= d;
        double s2 = 0.0; for (int j = 0; j < d; j++) s2 += (xs[j] - m) * (xs[j] - m) * (xs[j] - m) * (xs[j] - m); s2 /= d;
        int dn = d - 1;
        double dsum = 0.0, dasum = 0.0, dmax = 0.0, dmean;
        for (int j = 0; j < dn; j++) { dm[j] = xs[j + 1] - xs[j]; dsum += dm[j]; dasum += dm[j] > 0 ? dm[j] : -dm[j]; if ((dm[j] > 0 ? dm[j] : -dm[j]) > dmax) dmax = dm[j] > 0 ? dm[j] : -dm[j]; }
        dmean = dsum / dn;
        double dv = 0.0; for (int j = 0; j < dn; j++) dv += (dm[j] - dmean) * (dm[j] - dmean); dv /= dn;
        int h = d / 2, q = d / 4;
        double mh = 0.0, mh2 = 0.0, mq = 0.0, mq2 = 0.0;
        for (int j = h; j < d; j++) mh += xs[j]; mh /= (d - h);
        for (int j = 0; j < h; j++) mh2 += xs[j]; mh2 /= h;
        for (int j = 3 * q; j < d; j++) mq += xs[j]; mq /= (d - 3 * q);
        for (int j = 0; j < q; j++) mq2 += xs[j]; mq2 /= q;
        med[0] = xs[0]; med[d - 1] = xs[d - 1];
        double fmax = 0.0;
        for (int j = 1; j < d - 1; j++) {
            double a = xs[j - 1], b = xs[j], c = xs[j + 1];
            double lo1 = a < b ? a : b, hi1 = a < b ? b : a;
            double mm = lo1 > c ? lo1 : c; if (mm > hi1) mm = hi1;
            med[j] = mm;
            double r = xs[j] - mm; if (r < 0) r = -r; if (r > fmax) fmax = r;
        }
        long zc = 0;
        for (int j = 0; j < dn; j++) if ((xs[j + 1] - m) * (xs[j] - m) < 0) zc++;
        double hfsum = 0.0, hf2 = 0.0, hfmax = 0.0;
        for (int j = 0; j < d; j++) {
            double s = 0.0; int cnt = 0;
            for (int u = j - 2; u <= j + 2; u++) if (u >= 0 && u < d) { s += xs[u]; cnt++; }
            ma[j] = s / cnt; /* matches np.convolve only when cnt==5; edges handled below */
        }
        /* redo edges with implicit zeros to match np.convolve(mode="same") with ones(5)/5 */
        for (int j = 0; j < d; j++) {
            double s = 0.0;
            for (int u = j - 2; u <= j + 2; u++) if (u >= 0 && u < d) s += xs[u];
            ma[j] = s * 0.2;
            double r = xs[j] - ma[j];
            hfsum += r; hf2 += r * r; if (r < 0) r = -r; if (r > hfmax) hfmax = r;
        }
        double hfm = hfsum / d, hfstd = hf2 - d * hfm * hfm; if (hfstd < 0) hfstd = 0;
        hfstd = sqrt(hfstd / d);
        double tc2 = 0.0, num = 0.0, tmid = (d - 1) / 2.0;
        for (int j = 0; j < d; j++) { double tc = j - tmid; tc2 += tc * tc; num += (xs[j] - m) * tc; }
        double slope = num / tc2, lmax = 0.0;
        for (int j = 0; j < d; j++) {
            double r = xs[j] - (m + slope * (j - tmid));
            if (r < 0) r = -r; if (r > lmax) lmax = r;
        }
        double vv = am + 1e-9;
        f[0] = dmax; f[1] = dasum / dn; f[2] = dv < 0 ? 0 : sqrt(dv);
        f[3] = mh - mh2; f[4] = mq - mq2; f[5] = fmax;
        f[6] = (double)zc / dn;
        f[7] = hfstd / (sqrt(am) + 1e-9); f[8] = hfmax;
        f[9] = lmax; f[10] = s2 / (vv * vv) - 3.0;
        double score = bias;
        for (int j = 0; j < nf && j < 11; j++) score += W[j] * ((f[j] - mu[j]) / sd[j]);
        unsigned char out = score > lt ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```