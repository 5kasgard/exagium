```hypothesis
Family: label-featanom — a feature-based anomaly detector. Instead of per-byte tables, train.py extracts
nine interpretable window features (max first/second difference for spikes, half-mean shift for level shifts,
local-mean residual, half-wise zero-crossing counts and ACF peak lag/height differences for frequency changes),
then fits a standardized logistic model on them with Adam. Sinusoid windows are smooth and periodic, so these
statistics separate injected spikes (+-8sd jumps), level shifts (+6sd mean offset) and frequency changes
(changed period) far better than a linear model on raw byte values can; a linear model must learn the sinusoid
shape from scratch through a 64x256 table, while these features expose the anomaly signatures directly.
Failure mode: if dev accuracy of the feature model is <= label-linear's, the sinusoid variation dominates the
features and the hypothesis is refuted.
Cost: ~9 small loops of 64 samples per item, all O(1) memory — comparable to or cheaper than label-linear's
64 table lookups plus 64-wide dot products.
```
```python
"""label-featanom: feature-based anomaly detector for 64-byte ordinal windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Nine handcrafted features (max jump, max second difference, half-mean shift and |shift|, max local-mean
residual, zero-crossing difference and |difference| between halves, ACF peak-lag difference and peak-height
difference between halves), standardized, then logistic regression (Adam, minibatch 128).
Weights: int32 magic 0x46454131, d, nfeat; float32 mu[nfeat], sd[nfeat], w[nfeat], b."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 0.05, 1e-4, 128, 400
MAGIC = 0x46454131


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def acf_lag(h):
    """h: (n, L) float. Returns (peak normalized ACF value, its lag, lags 4..12)."""
    h = h - h.mean(axis=1, keepdims=True)
    den = (h * h).sum(axis=1) + 1e-12
    best = np.full(h.shape[0], -1e30)
    bl = np.zeros(h.shape[0])
    for lag in range(4, 13):
        a = (h[:, :h.shape[1] - lag] * h[:, lag:]).sum(axis=1) / den
        m = a > best
        best = np.where(m, a, best)
        bl = np.where(m, float(lag), bl)
    return best, bl


def features(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = v.shape
    f1 = np.abs(np.diff(v, axis=1)).max(axis=1)
    f2 = np.abs(v[:, 2:] - 2.0 * v[:, 1:-1] + v[:, :-2]).max(axis=1)
    f3 = v[:, d // 2:].mean(axis=1) - v[:, :d // 2].mean(axis=1)
    pad = np.pad(v, ((0, 0), (4, 4)), mode="edge")
    c = np.cumsum(pad, axis=1)
    loc = (c[:, 8:] - c[:, :-8]) / 9.0
    f4 = np.abs(v - loc).max(axis=1)
    h1 = v[:, :d // 2] - v[:, :d // 2].mean(axis=1, keepdims=True)
    h2 = v[:, d // 2:] - v[:, d // 2:].mean(axis=1, keepdims=True)
    zc1 = (h1[:, 1:] < 0.0).astype(np.int64) != (h1[:, :-1] < 0.0)
    zc2 = (h2[:, 1:] < 0.0).astype(np.int64) != (h2[:, :-1] < 0.0)
    n1, n2 = zc1.sum(axis=1), zc2.sum(axis=1)
    f5 = (n2 - n1).astype(np.float64)
    f6 = np.abs(n2 - n1).astype(np.float64)
    pa, la = acf_lag(h1)
    pb, lb = acf_lag(h2)
    f7 = np.abs(la - lb)
    f8 = np.abs(pa - pb)
    return np.stack([f1, f2, f3, np.abs(f3), f4, f5, f6, f7, f8], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = features(X)
    n, nf = F.shape
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    rng = np.random.default_rng(SEED)
    w = np.zeros(nf, np.float32)
    b = 0.0
    m = np.zeros(nf, np.float32); v_ = np.zeros(nf, np.float32)
    mb = 0.0; vb = 0.0
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx].astype(np.float32)
            logit = z @ w + b
            p = 1.0 / (1.0 + np.exp(-logit))
            g = (p - yy) / len(yy)
            gw = z.T @ g + L2 * w
            gb = g.sum()
            t += 1
            m = 0.9 * m + 0.1 * gw; v_ = 0.999 * v_ + 0.001 * gw * gw
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
            w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<2i", MAGIC, d) + struct.pack("<i", nf)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", float(b))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-featanom: ./infer weights.bin in.rec N
 * Recomputes the nine features of train.py per 64-byte record in double precision, z-scores them with the
 * stored mu/sd, and emits 1 if w.f + b > 0 else 0. Weights: magic, d, nfeat, mu[nf], sd[nf], w[nf], b. */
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

#define MAXF 16

static double F[MAXF];

/* compute nf features from d samples; assumes nf <= MAXF, d >= 16 */
static void compute_features(const unsigned char *xi, int d, int nf) {
    double v[512];
    for (int i = 0; i < d; i++) v[i] = xi[i] * (8.0 / 255.0) - 4.0;
    int half = d / 2;
    double f1 = 0, f2 = 0;
    for (int i = 0; i + 1 < d; i++) { double a = v[i + 1] - v[i]; if (a < 0) a = -a; if (a > f1) f1 = a; }
    for (int i = 0; i + 2 < d; i++) { double a = v[i + 2] - 2 * v[i + 1] + v[i]; if (a < 0) a = -a; if (a > f2) f2 = a; }
    double m1 = 0, m2 = 0;
    for (int i = 0; i < half; i++) { m1 += v[i]; m2 += v[half + i]; }
    m1 /= half; m2 /= (d - half);
    double f3 = m2 - m1;
    /* local mean residual, window 9, edge-padded */
    double f4 = 0;
    for (int i = 0; i < d; i++) {
        double s = 0;
        for (int j = i - 4; j <= i + 4; j++) s += v[j < 0 ? 0 : (j >= d ? d - 1 : j)];
        s /= 9.0;
        double a = v[i] - s; if (a < 0) a = -a; if (a > f4) f4 = a;
    }
    /* zero crossings per half around half means */
    int n1 = 0, n2 = 0;
    for (int i = 0; i + 1 < half; i++) if ((v[i] < m1) != (v[i + 1] < m1)) n1++;
    for (int i = half; i + 1 < d; i++) if ((v[i] < m2) != (v[i + 1] < m2)) n2++;
    double f5 = (double)(n2 - n1), f6 = n2 > n1 ? (double)(n2 - n1) : (double)(n1 - n2);
    /* ACF peak (lags 4..12) per half */
    double s1 = 0, s2 = 0;
    for (int i = 0; i < half; i++) { s1 += v[i]; s2 += v[half + i]; }
    double a1 = 0, a2 = 0, den1 = 0, den2 = 0;
    for (int i = 0; i < half; i++) { double u = v[i] - s1 / half, w = v[half + i] - s2 / (d - half); a1 += u; a2 += w; den1 += u * u; den2 += w * w; }
    a1 /= half; a2 /= (d - half);
    den1 += 1e-12; den2 += 1e-12;
    double best1 = -1e30, best2 = -1e30; int l1 = 4, l2 = 4;
    for (int lag = 4; lag <= 12; lag++) {
        double c1 = 0, c2 = 0;
        for (int i = 0; i + lag < half; i++) c1 += (v[i] - a1) * (v[i + lag] - a1);
        for (int i = half; i + lag < d; i++) c2 += (v[i] - a2) * (v[i + lag] - a2);
        c1 /= den1; c2 /= den2;
        if (c1 > best1) { best1 = c1; l1 = lag; }
        if (c2 > best2) { best2 = c2; l2 = lag; }
    }
    double f7 = l1 > l2 ? l1 - l2 : l2 - l1;
    double f8 = best1 - best2; if (f8 < 0) f8 = -f8;
    double raw[MAXF]; int nf0 = 0;
    raw[nf0++] = f1; raw[nf0++] = f2; raw[nf0++] = f3; raw[nf0++] = f3 < 0 ? -f3 : f3;
    raw[nf0++] = f4; raw[nf0++] = f5; raw[nf0++] = f6; raw[nf0++] = f7; raw[nf0++] = f8;
    for (int i = 0; i < nf; i++) F[i] = (i < nf0) ? raw[i] : 0.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x46454131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], nf = hd[2];
    if (nf < 1 || nf > MAXF || d < 16 || d > 4096 ||
        nw != 12 + 4L * (3 * nf + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 3), *sd = mu + nf, *w = sd + nf;
    float b = w[nf];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        compute_features(xi, d, nf);
        double s = b;
        for (int j = 0; j < nf; j++) s += w[j] * (double)((F[j] - mu[j]) / sd[j]);
        unsigned char out = s > 0.0 ? 1 : 0;
        fputc(4 > 0 ? 0 : 0, stdout); /* placeholder removed below */
        { unsigned char hdr[4] = {1, 0, 0, 0}; fwrite(hdr, 1, 4, stdout); }
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```