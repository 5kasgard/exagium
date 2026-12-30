```hypothesis
Family: "label-featlog" — a hand-crafted shape-statistics logistic model for anomaly windows.
Instead of learning per-byte table weights, train.py extracts 8 interpretable features per window
(mean, std, mean|first diff|, std of diff, max|second diff| for spikes, first/second-half mean gap for
level shifts, first/second-half lag-1 autocorrelation gap for frequency changes, and max deviation from
a 3-tap running median), z-scores them, fits L2-regularized logistic regression with full-batch Adam
(deterministic, seconds of CPU), and tunes the decision threshold on the card's tuning split
(last 20% of train.in) for accuracy. These features directly match the three injected anomaly types
(spike, level shift, frequency change), so a linear boundary in this space should separate classes far
better than 64 raw z-scored bytes can, at a fraction of the inference cost (8 features vs 64 table
lookups per item). Failure mode: if the checker shows dev accuracy at or below label-linear's, the
features are not capturing the anomaly types and the family should be dropped.
```

```python
"""label-featlog: shape-statistic features + L2 logistic regression for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, single thread, seed 1)
Features per window (values v = byte*8/255 - 4): mean, std, mean|diff|, std(diff), max|2nd diff|,
|mean(second half)-mean(first half)|, |lag1-autocorr(second half)-lag1-autocorr(first half)|,
max|v - median3(v)|. Weights: int32 magic 0x31464541, nf, d; float32 mu[nf], sd[nf], w[nf], bias, thr.
Predict 1 iff score > thr; thr tuned on the tuning split (last 20% of train.in, file order)."""
import json, math, struct, sys

import numpy as np

SEED, ITERS, LR, L2 = 1, 4000, 0.03, 1e-3


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def ac1(a):
    m = a.mean(1, keepdims=True)
    num = ((a[:, :-1] - m) * (a[:, 1:] - m)).sum(1)
    den = ((a[:, :-1] - m) ** 2).sum(1) + 1e-12
    return num / den


def features(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = v.shape
    h = d // 2
    d1 = np.diff(v, axis=1)
    d2 = v[:, 2:] - 2.0 * v[:, 1:-1] + v[:, :-2]
    vo = v.copy()
    vo[:, 1:-1] = np.median(np.stack([v[:, :-2], v[:, 1:-1], v[:, 2:]]), axis=0)
    return np.column_stack([
        v.mean(1),
        v.std(1),
        np.abs(d1).mean(1),
        d1.std(1),
        np.abs(d2).max(1),
        np.abs(v[:, h:].mean(1) - v[:, :h].mean(1)),
        np.abs(ac1(v[:, :h]) - ac1(v[:, h:])),
        np.abs(vo - v).max(1),
    ])


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    nf = F.shape[1]
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    n = len(y)
    rng = np.random.default_rng(SEED)
    w = np.zeros(nf)
    b = 0.0
    mw = np.zeros(nf); vw = np.zeros(nf)
    mb = vb = 0.0
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        gw = Z.T @ (p - y) / n + L2 * w
        gb = (p - y).mean()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (math.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    s = Z @ w + b
    # tune the decision threshold on the tuning split: last 20% of train.in, file order
    ts = s[int(n * 0.8):]
    ty = y[int(n * 0.8):]
    cands = np.unique(np.quantile(ts, np.linspace(0.0, 1.0, 401)))
    best_thr, best_acc = 0.0, -1.0
    for thr in cands:
        acc = ((ts > thr).astype(np.float64) == ty).mean()
        if acc >= best_acc:
            best_acc, best_thr = acc, float(thr)
    out = struct.pack("<3i", 0x31464541, nf, d)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes() + w.astype("<f4").tobytes()
    out += struct.pack("<2f", float(b), best_thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlog inference: ./infer weights.bin in.rec N
 * Weights: int32 magic 0x31464541, nf, d; float32 mu[nf], sd[nf], w[nf], bias, thr.
 * Per d-byte record: v[i] = b*8/255 - 4; 8 shape features; score = sum w*(f-mu)/sd + bias;
 * output one byte: 1 iff score > thr. */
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

static double ac1(const double *a, int m) {
    double mean = 0.0, num = 0.0, den = 0.0;
    for (int i = 0; i < m; i++) mean += a[i];
    mean /= m;
    for (int i = 0; i + 1 < m; i++) {
        double u = a[i] - mean, v = a[i + 1] - mean;
        num += u * v; den += u * u;
    }
    return num / (den + 1e-12);
}

static double med3(double a, double b, double c) {
    if (a > b) { double t = a; a = b; b = t; }
    if (b > c) { double t = b; b = c; c = t; }
    if (a > b) { double t = a; a = b; b = t; }
    return b;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || memcmp(wb, "\x41\x45\x46\x31", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nf, d;
    memcpy(&nf, wb + 4, 4); memcpy(&d, wb + 8, 4);
    if (nf != 8 || d < 8 || d % 2 != 0 || d > 4096 ||
        nw != 12L + 4L * (3L * nf + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12), *sd = mu + nf, *w = sd + nf;
    float bias, thr;
    memcpy(&bias, w + nf, 4); memcpy(&thr, w + nf + 1, 4);
    int h = d / 2;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *v = malloc(sizeof(double) * d);
    double *vo = malloc(sizeof(double) * d);
    double *a1 = malloc(sizeof(double) * (d - 1));
    double *F = malloc(sizeof(double) * nf);
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        pos += 4;
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) v[j] = x[pos + j] * (8.0 / 255.0) - 4.0;
        pos += k;
        double mean = 0.0, m2 = 0.0;
        for (int j = 0; j < d; j++) mean += v[j];
        mean /= d;
        for (int j = 0; j < d; j++) m2 += (v[j] - mean) * (v[j] - mean);
        double sdv = sqrt(m2 / d);
        for (int j = 0; j + 1 < d; j++) a1[j] = v[j + 1] - v[j];
        double admean = 0.0, adm2 = 0.0, maxd2 = 0.0, maxmed = 0.0;
        for (int j = 0; j + 1 < d; j++) admean += fabs(a1[j]);
        admean /= (d - 1);
        for (int j = 0; j + 1 < d; j++) adm2 += (a1[j] - admean) * (a1[j] - admean);
        double ads = sqrt(adm2 / (d - 1));
        for (int j = 0; j + 2 < d; j++) {
            double dd = fabs(v[j + 2] - 2.0 * v[j + 1] + v[j]);
            if (dd > maxd2) maxd2 = dd;
        }
        double mh = 0.0, ml = 0.0;
        for (int j = 0; j < h; j++) { ml += v[j]; mh += v[h + j]; }
        ml /= h; mh /= h;
        for (int j = 0; j < d; j++) {
            vo[j] = v[j];
            if (j > 0 && j + 1 < d) vo[j] = med3(v[j - 1], v[j], v[j + 1]);
            double dv = fabs(vo[j] - v[j]);
            if (dv > maxmed) maxmed = dv;
        }
        F[0] = mean; F[1] = sdv; F[2] = admean; F[3] = ads; F[4] = maxd2;
        F[5] = fabs(mh - ml); F[6] = fabs(ac1(v, h) - ac1(v + h, h)); F[7] = maxmed;
        double s = bias;
        for (int j = 0; j < nf; j++) s += (double)w[j] * (F[j] - (double)mu[j]) / ((double)sd[j] + 1e-30);
        unsigned char out = (s > (double)thr) ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```