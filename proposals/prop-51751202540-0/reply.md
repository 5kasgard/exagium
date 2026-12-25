```hypothesis
Family: feat-lr — a hand-crafted anomaly-feature extractor (decoded sinusoid: linear detrend residual
stats, first/second-difference extremes, level shift between halves, rolling-window max std, zero
crossings, energy) feeding a z-scored logistic regression trained with deterministic Adam.
Why: injected anomalies (spike, +6sd level shift, frequency change) map directly onto these features,
so a linear model on 12 informative features should beat 256-way byte lookup tables (label-linear),
which must learn the sinusoid shape from scratch. Features are cheap: O(64) per item.
Falsified if dev accuracy <= label-linear's or cost per item is higher.
```

```python
"""feat-lr: hand-crafted anomaly features + z-scored logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features are computed on the decoded float signal v = x*8/255 - 4 (inverse of the card's quantization).
Weights file: int32 magic 0x46414C31 ('FAL1'), int32 nfeat, int32 nclasses;
float32 mu[nfeat], sd[nfeat], W[nfeat*nclasses], b[nclasses]."""
import json, struct, sys

import numpy as np

SEED, LR, L2, EPOCHS = 1, 0.05, 1e-4, 300


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(v):
    d = np.diff(v)
    d2 = np.diff(v, 2)
    t = np.arange(64.0)
    tc = t - t.mean()
    slope = float((tc * v).sum() / (tc * tc).sum())
    resid = v - (v.mean() + slope * tc)
    roll = np.array([v[i:i + 8].std() for i in range(57)])
    zc = float(np.sum(d[1:] * d[:-1] < 0.0)) / 63.0
    h1, h2 = v[:32], v[32:]
    return np.array([
        v.mean(), v.std(), slope, resid.std(), np.abs(resid).max(),
        np.abs(d).max(), np.abs(d2).max(), float((d * d).mean()),
        roll.max(), zc,
        h2.mean() - h1.mean(),
        np.abs(h2 - h1.mean()).max() - np.abs(h1 - h1.mean()).max(),
    ])


def main():
    card = json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    keys = records(sys.argv[3])
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    X = X * (8.0 / 255.0) - 4.0
    y = np.array([r[0] for r in keys], dtype=np.int64)
    C = card["classes"]
    F = np.stack([features(v) for v in X])
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd)
    n, nf = Z.shape
    rng = np.random.default_rng(SEED)
    W = np.zeros((nf, C))
    b = np.zeros(C)
    m = np.zeros_like(W); v_ = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    for ep in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, 64):
            idx = order[s:s + 64]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(1, keepdims=True)
            P = np.exp(S); P /= P.sum(1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            P /= len(yy)
            gW = z.T @ P + L2 * W
            gb = P.sum(0)
            t = ep * n + s + 1
            m = 0.9 * m + 0.1 * gW; v_ = 0.999 * v_ + 0.001 * gW * gW
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
            W -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x46414C31, nf, C, d)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-lr: ./infer weights.bin in.rec N
 * Recomputes the same 12 hand-crafted features in double, z-scores, applies linear logistic scores,
 * outputs argmax class (first max wins). Weights: int32 magic 0x46414C31, nfeat, nclasses, d;
 * float32 mu[nf], sd[nf], W[nf*C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 12

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static void feats(const unsigned char *xb, int d, double *f) {
    double v[4096];
    int n = d < 4096 ? d : 4096;
    double mean = 0.0;
    for (int i = 0; i < n; i++) { v[i] = (double)xb[i] * (8.0 / 255.0) - 4.0; mean += v[i]; }
    mean /= n;
    double var = 0.0;
    for (int i = 0; i < n; i++) var += (v[i] - mean) * (v[i] - mean);
    var /= n;
    double sd = sqrt(var);
    double tmean = (n - 1) / 2.0, tvar = 0.0;
    for (int i = 0; i < n; i++) { double t = i - tmean; tvar += t * t; }
    double slope = 0.0;
    for (int i = 0; i < n; i++) slope += (i - tmean) * (v[i] - mean);
    slope /= tvar;
    double rs2 = 0.0, rmax = 0.0, r1sum = 0.0, r2sum = 0.0, a1sum = 0.0, a2sum = 0.0;
    for (int i = 0; i < n; i++) {
        double r = v[i] - (mean + slope * (i - tmean));
        rs2 += r * r;
        if (fabs(r) > rmax) rmax = fabs(r);
        if (i < n / 2) { r1sum += r * r; a1sum += fabs(r); }
        else { r2sum += r * r; a2sum += fabs(r); }
    }
    double rsd = sqrt(rs2 / n);
    double dmax = 0.0, d2max = 0.0, esum = 0.0, zc = 0.0;
    for (int i = 0; i + 1 < n; i++) {
        double dd = v[i + 1] - v[i];
        if (fabs(dd) > dmax) dmax = fabs(dd);
        esum += dd * dd;
        if (i + 2 < n) {
            double d2 = v[i + 2] - 2 * v[i + 1] + v[i];
            if (fabs(d2) > d2max) d2max = fabs(d2);
        }
        if (i > 0 && dd * (v[i] - v[i - 1]) < 0) zc += 1.0;
    }
    double rollmax = 0.0;
    for (int i = 0; i + 8 <= n; i++) {
        double m = 0.0, s = 0.0;
        for (int k = 0; k < 8; k++) m += v[i + k];
        m /= 8.0;
        for (int k = 0; k < 8; k++) s += (v[i + k] - m) * (v[i + k] - m);
        s = sqrt(s / 8.0);
        if (s > rollmax) rollmax = s;
    }
    double h1m = 0.0, h2m = 0.0;
    int h = n / 2;
    for (int i = 0; i < h; i++) { h1m += v[i]; h2m += v[i + h]; }
    h1m /= h; h2m /= h;
    f[0] = mean; f[1] = sd; f[2] = slope; f[3] = rsd; f[4] = rmax;
    f[5] = dmax; f[6] = d2max; f[7] = esum / (n > 1 ? n - 1 : 1);
    f[8] = rollmax; f[9] = zc / (n > 1 ? n - 1 : 1);
    f[10] = h2m - h1m;
    f[11] = (a2sum / (n - h) - a1sum / h);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46414C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], C = hd[2], d = hd[3];
    if (nf < 1 || nf > 4096 || C < 1 || C > 256 || d < 1 ||
        nw != 16 + 4L * (2L * nf + (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + nf;
    const float *W = sd + nf, *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF > 32 ? NF : 32];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        if (nf > 32) { fprintf(stderr, "too many features\n"); return 3; }
        feats(x + pos + 4, d, f);
        pos += 4 + k;
        double s[256];
        for (int c = 0; c < C; c++) {
            s[c] = b[c];
            for (int j = 0; j < nf; j++) s[c] += (double)W[(long)j * C + c] * ((f[j] - mu[j]) / sd[j]);
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```