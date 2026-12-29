```hypothesis
Family: label-anofeat — a hand-crafted "anomaly residual" feature set + logistic head, trained with class-weighted
Adam on the features. For each 64-sample window we strip the best-fitting single sinusoid (grid over d/4
frequencies, least-squares with constant term, chosen by minimum SSE) and summarize the residual: std, max,
mean-abs, excess kurtosis, lag-1 autocorrelation, fraction of samples >3 sigma, plus raw-signal stats (mean,
std, max/mean abs first and second differences). Rationale: the three injected anomaly types (spike, level
shift, frequency change) each leave a distinctive signature in a single-sinusoid residual (isolated huge
residual, step/autocorrelated residual, broadband inflated residual), so ~12 monotone features should separate
the 10% positives far better than a 64-input linear table (label-linear) that must learn sinusoid structure
from scratch; inference is ~16 least-squares fits per item, far cheaper than any table dot product.
Falsification: if dev accuracy of this family is <= label-linear's on the same split, or the residual features
are uninformative (weights collapse to the majority prior), the hypothesis fails.
```

```python
"""label-anofeat: sinusoid-residual anomaly features + weighted logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
Features per window (d bytes -> values /255): [mean, std, max|d1|, mean|d1|,
resid std, max|r|, mean|r|, excess kurtosis of r, frac |r|>3sr, lag-1 autocorr of r,
max|diff(r)|, max|d2|] where r = x - best single-sinusoid+const LS fit (SSE-min over d/4 freqs).
Weights file: int32 magic 0x414E4F46, d, F, C=2; float32 mu[F], sd[F], W[F], b.
infer predicts class 1 iff W.z + b > 0 (class 0 score fixed at 0)."""
import json, struct, sys

import numpy as np


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    n, d = X.shape
    x = X.astype(np.float64) / 255.0
    t = np.arange(d, dtype=np.float64)
    NF = max(1, d // 4)
    resid = np.empty((n, d))
    sse_best = np.full(n, np.inf)
    for k in range(NF):
        f = (k + 1) / d
        D = np.stack([np.ones(d), np.cos(2 * np.pi * f * t), np.sin(2 * np.pi * f * t)], axis=1)
        Ginv = np.linalg.inv(D.T @ D)
        P = Ginv @ D.T                      # 3 x d
        a = x @ P.T                         # n x 3 coefficients
        r = x - a @ D.T
        sse = (x * x).sum(1) - (a * (x @ D)).sum(1)
        m = sse < sse_best
        resid[m] = r[m]
        sse_best[m] = sse[m]
    dx = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    rd = np.diff(resid, axis=1)
    sr = resid.std(1)
    src = np.where(sr > 1e-12, sr, 1.0)
    rc = resid - resid.mean(1, keepdims=True)
    m2 = (rc * rc).mean(1)
    kurt = (rc ** 4).mean(1) / np.maximum(m2 * m2, 1e-24) - 3.0
    ac1 = (rc[:, :-1] * rc[:, 1:]).sum(1) / np.maximum((rc[:, :-1] ** 2).sum(1), 1e-24)
    frac = (np.abs(resid) > 3 * sr[:, None]).mean(1)
    F = np.stack([
        x.mean(1), x.std(1), np.abs(dx).max(1), np.abs(dx).mean(1),
        sr, np.abs(resid).max(1), np.abs(resid).mean(1), kurt,
        frac, ac1, np.abs(rd).max(1), np.abs(d2).max(1),
    ], axis=1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    n, nf = F.shape
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    n1 = y.sum()
    n0 = n - n1
    wpos = (n0 / n1) if n1 > 0 else 1.0
    w = np.where(y == 1, wpos, 1.0)
    w /= w.mean()
    wv = np.zeros(nf)
    b = 0.0
    m = np.zeros(nf); v = np.zeros(nf); mb = vb = 0.0
    lr = 0.05
    for it in range(1, 3001):
        p = 1.0 / (1.0 + np.exp(-(Z @ wv + b)))
        g = (p - y) * w
        gw = Z.T @ g / n
        gb = g.mean()
        m = 0.9 * m + 0.1 * gw
        v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        wv -= lr * (m / (1 - 0.9 ** it)) / (np.sqrt(v / (1 - 0.999 ** it)) + 1e-8)
        b -= lr * (mb / (1 - 0.9 ** it)) / (np.sqrt(vb / (1 - 0.999 ** it)) + 1e-8)
    out = struct.pack("<4i", 0x414E4F46, X.shape[1], nf, 2)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += wv.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat inference: ./infer weights.bin in.rec N
 * Recomputes the same sinusoid-residual features as train.py in double precision,
 * standardizes, scores class 1 = W.z + b (class 0 score 0), argmax (tie -> 0).
 * Weights: int32 magic 0x414E4F46, d, F, C(=2); float32 mu[F], sd[F], W[F], b. */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, F, C;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != 0x414E4F46 || d < 3 || F < 1 || C != 2 ||
        nw != 16 + 4L * (3L * F + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16), *sd = mu + F, *W = sd + F;
    float bf; memcpy(&bf, W + F, 4);
    int nf = d / 4; if (nf < 1) nf = 1;
    double *ct = malloc((size_t)nf * d * sizeof(double));
    double *st = malloc((size_t)nf * d * sizeof(double));
    double *Gi = malloc((size_t)nf * 9 * sizeof(double));
    if (!ct || !st || !Gi) { fprintf(stderr, "oom\n"); return 3; }
    for (int k = 0; k < nf; k++) {
        double f = (double)(k + 1) / (double)d;
        double Sc = 0, Ss = 0, Scc = 0, Sss = 0, Scs = 0;
        for (int j = 0; j < d; j++) {
            double c = cos(2.0 * M_PI * f * j), s = sin(2.0 * M_PI * f * j);
            ct[(long)k * d + j] = c; st[(long)k * d + j] = s;
            Sc += c; Ss += s; Scc += c * c; Sss += s * s; Scs += c * s;
        }
        double G[9] = { (double)d, Sc, Ss, Sc, Scc, Scs, Ss, Scs, Sss };
        double det = G[0] * (G[4] * G[8] - G[5] * G[7])
                   - G[1] * (G[3] * G[8] - G[5] * G[6])
                   + G[2] * (G[3] * G[7] - G[4] * G[6]);
        if (fabs(det) < 1e-12) det = 1e-12;
        double *I = Gi + (long)k * 9;
        I[0] = (G[4] * G[8] - G[5] * G[7]) / det;
        I[1] = (G[2] * G[7] - G[1] * G[8]) / det;
        I[2] = (G[1] * G[5] - G[2] * G[4]) / det;
        I[3] = (G[5] * G[6] - G[3] * G[8]) / det;
        I[4] = (G[0] * G[8] - G[2] * G[6]) / det;
        I[5] = (G[2] * G[3] - G[0] * G[5]) / det;
        I[6] = (G[3] * G[7] - G[4] * G[6]) / det;
        I[7] = (G[1] * G[6] - G[0] * G[7]) / det;
        I[8] = (G[0] * G[4] - G[1] * G[3]) / det;
    }
    double *x = malloc((size_t)d * sizeof(double));
    double *r = malloc((size_t)d * sizeof(double));
    unsigned char *inp = N ? slurp(argv[2], &nx) : NULL;
    unsigned char ob = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *rec = next_rec(inp, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double sum = 0, sumsq = 0;
        for (int j = 0; j < d; j++) { x[j] = rec[j] / 255.0; sum += x[j]; sumsq += x[j] * x[j]; }
        double best = 1e300, a0 = 0, a1 = 0, a2 = 0; int bk = 0;
        for (int q = 0; q < nf; q++) {
            double dc = 0, ds = 0;
            for (int j = 0; j < d; j++) { dc += x[j] * ct[(long)q * d + j]; ds += x[j] * st[(long)q * d + j]; }
            double rhs[3] = { sum, dc, ds }, a[3];
            for (int t = 0; t < 3; t++) {
                const double *I = Gi + (long)q * 9;
                a[t] = I[t * 3] * rhs[0] + I[t * 3 + 1] * rhs[1] + I[t * 3 + 2] * rhs[2];
            }
            double sse = sumsq - (a[0] * sum + a[1] * dc + a[2] * ds);
            if (sse < best) { best = sse; a0 = a[0]; a1 = a[1]; a2 = a[2]; bk = q; }
        }
        for (int j = 0; j < d; j++)
            r[j] = x[j] - (a0 + a1 * ct[(long)bk * d + j] + a2 * st[(long)bk * d + j]);
        /* features */
        double mean = sum / d, m2v = 0;
        for (int j = 0; j < d; j++) { double e = x[j] - mean; m2v += e * e; }
        double xsd = sqrt(m2v / d);
        double mxd1 = 0, mad1 = 0, mxd2 = 0;
        for (int j = 0; j + 1 < d; j++) { double v = fabs(x[j + 1] - x[j]); if (v > mxd1) mxd1 = v; mad1 += v; }
        mad1 /= (d > 1 ? d - 1 : 1);
        for (int j = 0; j + 2 < d; j++) { double v = fabs(x[j + 2] - 2 * x[j + 1] + x[j]); if (v > mxd2) mxd2 = v; }
        double rm = 0; for (int j = 0; j < d; j++) rm += r[j]; rm /= d;
        double rs2 = 0, mxd = 0;
        for (int j = 0; j < d; j++) { double e = r[j] - rm; rs2 += e * e; }
        double rsd = sqrt(rs2 / d);
        double mxr = 0, mar = 0, m4 = 0, ac = 0, mxrd = 0;
        long cnt = 0;
        for (int j = 0; j < d; j++) {
            double e = r[j] - rm, av = fabs(r[j]);
            if (av > mxr) mxr = av; mar += av; m4 += e * e * e * e;
            if (av > 3.0 * rsd) cnt++;
            if (j + 1 < d) { double dv = fabs(r[j + 1] - r[j]); if (dv > mxrd) mxrd = dv; }
        }
        mar /= d;
        double m2r = rs2 / d;
        double kurt = (m2r > 1e-24) ? m4 / d / (m2r * m2r) - 3.0 : 0.0;
        double ac1 = (rs2 > 1e-24) ? ac / rs2 : 0.0;
        for (int j = 0; j + 1 < d; j++) ac += (r[j] - rm) * (r[j + 1] - rm);
        ac1 = (rs2 > 1e-24) ? ac / rs2 : 0.0;
        double frac = (double)cnt / d, sr = rsd;
        double fv[12] = { mean, xsd, mxd1, mad1, sr, mxr, mar, kurt, frac, ac1, mxrd, mxd2 };
        double score = (double)bf;
        for (int t = 0; t < F && t < 12; t++) {
            double z = (sd[t] != 0.0f) ? (fv[t] - (double)mu[t]) / (double)sd[t] : 0.0;
            score += (double)W[t] * z;
        }
        ob = (score > 0.0) ? 1 : 0;
        put_rec(stdout, &ob, 1);
    }
    return 0;
}
```