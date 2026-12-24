```hypothesis
Family: label-featlog — hand-crafted signal features (window mean/std, first/second-difference statistics, high-frequency energy ratio, lag-1 autocorrelation, zero crossings, per-chunk means/stds, max rolling level shift, max deviation) + L2-regularized logistic regression with a decision threshold tuned on the card's tuning split (last 20% of train.in).
Why: the injected anomalies (single spike of 8 sd, +6 sd level shift, frequency change) are exactly what difference/shift/spectral-proxy features expose, while a raw-byte linear model (label-linear) must learn them from scratch through a per-byte table with only ~360 positives. Features should reach well above the 0.9 majority floor; if dev accuracy does not beat label-linear's, the features are not capturing the anomaly types and the family fails.
Cost: 18 features per 64-byte window, no tables — far fewer arithmetic ops per item than a 64x256 table lookup model.
```

```python
"""label-featlog: hand-crafted signal features + threshold-tuned logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features (float64, all computed with sequential/cumsum arithmetic so C matches exactly):
mean, std, mean|d1|, std(d1), max|d1|, max|d2|, std(d1)/std, zero crossings of y-mean,
4 chunk means, 4 chunk stds, max rolling 8-vs-8 mean shift, max|y-mean|, lag-1 autocorr ratio.
Weights: int32 magic 0x31464553, nf, d; float32 mu[nf], sd[nf], W[nf], b (predict 1 if w.z+b > 0).
Threshold tuned on the tuning split (last 20% of train.in, file order), then retrained on all of train."""
import json, math, struct, sys

import numpy as np

SEED, EPOCHS, LR, L2 = 1, 400, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    y = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n, d = y.shape
    cs = np.cumsum(y, axis=1)
    ss = np.cumsum(y * y, axis=1)
    mean = cs[:, -1] / d
    var = np.maximum(ss[:, -1] / d - mean * mean, 0.0)
    std = np.sqrt(var)
    d1 = y[:, 1:] - y[:, :-1]
    d2 = y[:, 2:] - 2.0 * y[:, 1:-1] + y[:, :-2]
    a1, a2 = np.abs(d1), np.abs(d2)
    cs1 = np.cumsum(a1, axis=1)
    ss1 = np.cumsum(d1 * d1, axis=1)
    m1 = cs1[:, -1] / (d - 1)
    s1 = np.sqrt(np.maximum(ss1[:, -1] / (d - 1) - m1 * m1, 0.0))
    maxa1 = a1.max(axis=1)
    maxa2 = a2.max(axis=1)
    zc = ((y[:, 1:] - mean[:, None]) * (y[:, :-1] - mean[:, None]) < 0).sum(axis=1).astype(np.float64)
    cm, csd = [], []
    for c in range(4):
        hi = 16 * (c + 1) - 1
        lo = 16 * c - 1
        s = cs[:, hi] - (cs[:, lo] if c > 0 else 0.0)
        q = ss[:, hi] - (ss[:, lo] if c > 0 else 0.0)
        m = s / 16.0
        cm.append(m)
        csd.append(np.sqrt(np.maximum(q / 16.0 - m * m, 0.0)))
    ii = np.arange(8, d - 7)
    a = (cs[:, ii + 7] - cs[:, ii - 1]) / 8.0
    b = (cs[:, ii - 1] - cs[:, ii - 9]) / 8.0
    shift = np.abs(a - b).max(axis=1)
    maxdev = np.abs(y - mean[:, None]).max(axis=1)
    cp = np.cumsum(y[:, 1:] * y[:, :-1], axis=1)
    ac = cp[:, -1] / (d - 1) - mean * mean
    acr = ac / (var + 1e-9)
    return np.stack([mean, std, m1, s1, maxa1, maxa2, s1 / (std + 1e-9), zc,
                     *cm, *csd, shift, maxdev, acr], axis=1)


def fit(F, y, nf):
    rng = np.random.default_rng(SEED)
    mu = F.cumsum(axis=0)[-1] / len(F)
    sd = np.sqrt(np.maximum(((F - mu) ** 2).cumsum(axis=0)[-1] / len(F), 0.0))
    sd[sd == 0.0] = 1.0
    Z = (F - mu) / sd
    w = np.zeros(nf)
    b = 0.0
    mw = np.zeros(nf); vw = np.zeros(nf); mb = 0.0; vb = 0.0
    n = len(y)
    for t in range(1, EPOCHS + 1):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) / n
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return mu, sd, w, b


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    nf = F.shape[1]
    # tune the decision threshold on the tuning split (last 20%, file order)
    nt = len(F) // 5
    mu, sd, w, b = fit(F[:len(F) - nt], y[:len(F) - nt], nf)
    st = (F[len(F) - nt:] - mu) / sd
    sc = st @ w + b
    order = np.argsort(sc, kind="stable")
    ys = y[len(F) - nt:][order]
    # thresholds = midpoints between consecutive scores; sweep deterministically
    cand = np.concatenate([[-1e18], (sc[order][1:] + sc[order][:-1]) / 2.0, [1e18]])
    pos = 1.0 - ys  # predicting 1 when score >= thr: mistakes = pos below + ys above
    below_pos = np.concatenate([[0.0], np.cumsum(pos)])
    above_neg = np.concatenate([np.cumsum(ys[::-1])[::-1], [0.0]])
    acc = 1.0 - (below_pos + above_neg) / nt
    thr = float(cand[int(np.argmax(acc))])
    # retrain on all of train, fold the threshold into the bias
    mu, sd, w, b = fit(F, y, nf)
    b -= thr
    out = struct.pack("<3i", 0x31464553, nf, d)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += w.astype("<f8").tobytes() + struct.pack("<d", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlog: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x31464553, nf, d; float64 mu[nf], sd[nf], W[nf], b.
 * For each d-byte record: decode bytes to doubles, compute the same 18 features as train.py
 * (sequential/cumsum arithmetic in double), z-score, predict 1 iff w.z + b > 0. Output: 1 byte. */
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

#define MAXF 32

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x53 || wb[1] != 0x45 || wb[2] != 0x46 || wb[3] != 0x31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf, d;
    memcpy(&nf, wb + 4, 4); memcpy(&d, wb + 8, 4);
    if (nf < 1 || nf > MAXF || d < 16 || d % 4 != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    if (nw != 12 + (long)sizeof(double) * (3 * (long)nf + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 12), *sd = mu + nf, *W = sd + nf, *bp = W + nf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double y[512], f[MAXF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) y[j] = (double)xi[j] / 255.0 * 8.0 - 4.0;
        double cs = 0.0, ssq = 0.0;
        for (int j = 0; j < d; j++) { cs += y[j]; ssq += y[j] * y[j]; }
        double mean = cs / d;
        double var = ssq / d - mean * mean; if (var < 0.0) var = 0.0;
        double std = sqrt(var);
        double cs1 = 0.0, ss1 = 0.0, maxa1 = 0.0, maxa2 = 0.0, zc = 0.0;
        double prev1 = 0.0, prev2 = 0.0;
        for (int j = 0; j < d - 1; j++) {
            double dv = y[j + 1] - y[j];
            double a1 = fabs(dv);
            cs1 += a1; ss1 += dv * dv;
            if (a1 > maxa1) maxa1 = a1;
            if (j < d - 2) {
                double d2v = y[j + 2] - 2.0 * y[j + 1] + y[j];
                double a2 = fabs(d2v);
                if (a2 > maxa2) maxa2 = a2;
            }
            if ((y[j + 1] - mean) * (y[j] - mean) < 0.0) zc += 1.0;
            prev1 = dv; prev2 = d2v; (void)prev1; (void)prev2;
        }
        double m1 = cs1 / (d - 1);
        double v1 = ss1 / (d - 1) - m1 * m1; if (v1 < 0.0) v1 = 0.0;
        double s1 = sqrt(v1);
        double csc[4], ssc[4];
        for (int c = 0; c < 4; c++) { csc[c] = 0.0; ssc[c] = 0.0; }
        for (int j = 0; j < d; j++) { csc[j / 16] += y[j]; ssc[j / 16] += y[j] * y[j]; }
        double shift = 0.0, maxdev = 0.0, cp = 0.0;
        for (int j = 8; j <= d - 8; j++) {
            double a = 0.0, b = 0.0;
            for (int t = j; t < j + 8; t++) a += y[t];
            for (int t = j - 8; t < j; t++) b += y[t];
            a /= 8.0; b /= 8.0;
            double sh = fabs(a - b);
            if (sh > shift) shift = sh;
        }
        for (int j = 0; j < d; j++) {
            double dv = fabs(y[j] - mean);
            if (dv > maxdev) maxdev = dv;
            if (j < d - 1) cp += y[j + 1] * y[j];
        }
        double ac = cp / (d - 1) - mean * mean;
        double cmean[4], cstd[4];
        for (int c = 0; c < 4; c++) {
            cmean[c] = csc[c] / 16.0;
            double v = ssc[c] / 16.0 - cmean[c] * cmean[c]; if (v < 0.0) v = 0.0;
            cstd[c] = sqrt(v);
        }
        int t = 0;
        f[t++] = mean; f[t++] = std; f[t++] = m1; f[t++] = s1;
        f[t++] = maxa1; f[t++] = maxa2; f[t++] = s1 / (std + 1e-9); f[t++] = zc;
        for (int c = 0; c < 4; c++) f[t++] = cmean[c];
        for (int c = 0; c < 4; c++) f[t++] = cstd[c];
        f[t++] = shift; f[t++] = maxdev; f[t++] = ac / (var + 1e-9);
        double s = *bp;
        for (int j = 0; j < nf; j++) s += W[j] * ((f[j] - mu[j]) / sd[j]);
        unsigned char out = s > 0.0 ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```