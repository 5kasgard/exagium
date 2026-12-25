```hypothesis
Family: feat-logit — hand-crafted time-series anomaly features (mean, sd, extremes, max robust z, first/second difference energies, lag-1 autocorrelation, high-frequency energy ratio, kurtosis, tail fraction, best split-point level shift, segment-mean spread) + a multinomial logistic head trained with Adam on numpy.

Why: the injected anomalies are structural (single spike ±8 sd, level shift, frequency change), so scalar statistics that are sensitive to outliers, steps, and spectral content should separate classes far better than a per-byte linear table, which must learn the same detectors implicitly through 64 independent byte weights. The feature set is tiny, so training is fast and inference is a few microseconds per window in C.

Falsifier: if dev accuracy of feat-logit does not exceed label-linear's dev accuracy (or match it at lower ns/item), the structural statistics are not capturing the injected anomaly types and the family should be dropped.
```

```python
"""feat-logit: hand-crafted anomaly statistics + multinomial logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Each 64-byte window is mapped to fixed scalar features (see FEATURES list); features are z-scored on
training statistics and fed to softmax logistic regression trained by Adam.
Weights file: int32 magic 0x464C5431, nfeat, C; float32 mu[nf], sd[nf], W[C][nf], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 5e-2, 1e-4, 64, 400
MAGIC = 0x464C5431
EPS = 1e-9


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(v):
    """v: (n, L) float64 real-valued samples. Returns (n, nf) float64."""
    n, L = v.shape
    mean = v.mean(axis=1)
    sd = v.std(axis=1) + EPS
    z = (v - mean[:, None]) / sd[:, None]
    az = np.abs(z)
    d1 = np.diff(v, axis=1)
    d2 = np.diff(v, 2, axis=1)
    ad1, ad2 = np.abs(d1), np.abs(d2)
    e1 = (d1 * d1).sum(axis=1) + EPS
    ac = (d1[:, :-1] * d1[:, 1:]).sum(axis=1) / e1
    hf = (d2 * d2).sum(axis=1) / e1
    kurt = (z ** 4).mean(axis=1)
    frac3 = (az > 3.0).mean(axis=1)
    # best split-point mean shift
    c = np.cumsum(v, axis=1)
    tot = c[:, -1:]
    left = c[:, :L - 1] / np.arange(1, L, dtype=np.float64)[None, :]
    right = (tot - c[:, :L - 1]) / np.arange(L - 1, 0, -1, dtype=np.float64)[None, :]
    split = np.abs(left - right).max(axis=1)
    # spread of 4 segment means
    seg = v.reshape(n, 4, L // 4).mean(axis=2)
    segspread = seg.max(axis=1) - seg.min(axis=1)
    return np.column_stack([
        mean, sd, v.max(axis=1), v.min(axis=1),
        az.max(axis=1),
        ad1.mean(axis=1), ad1.max(axis=1),
        ad2.mean(axis=1), ad2.max(axis=1),
        ac, hf, kurt, frac3, split, segspread,
    ])


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    v = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    F = features(v)
    nf = F.shape[1]
    mu, sd = F.mean(axis=0), F.std(axis=0) + EPS
    Z = ((F - mu) / sd).astype(np.float64)
    rng = np.random.default_rng(SEED)
    W = np.zeros((C, nf), np.float64)
    b = np.zeros(C, np.float64)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    n = len(y)
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            zb, yy = Z[idx], y[idx]
            S = zb @ W.T + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            G = (P / len(yy)).astype(np.float64)
            gW = G.T @ zb + L2 * W
            gb = G.sum(axis=0)
            t += 1
            for p, g, m, vv in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m *= 0.9; m += 0.1 * g
                vv *= 0.999; vv += 0.001 * g * g
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, nf, C, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-logit inference: ./infer weights.bin in.rec N
 * Recomputes the same window statistics as train.py and applies the logistic head.
 * Weights: int32 magic 0x464C5431, nfeat, C, pad; float32 mu[nf], sd[nf], W[C][nf], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXL 64
#define MAXF 32
#define EPS 1e-9

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464C5431) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], C = hd[2];
    if (nf < 1 || nf > MAXF || C < 1 || C > 256 ||
        nw != 16 + 4L * (2 * nf + (long)C * nf + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + nf;
    const float *W = sd + nf, *b = W + (long)C * nf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out1;
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        const unsigned char *r = x + pos + 4; pos += 4 + k;
        int L = (int)k;
        double v[MAXL];
        if (L < 2 || L > MAXL) { fprintf(stderr, "bad length %u\n", k); return 3; }
        double mean = 0;
        for (int j = 0; j < L; j++) { v[j] = r[j] / 255.0 * 8.0 - 4.0; mean += v[j]; }
        mean /= L;
        double sdv = 0;
        for (int j = 0; j < L; j++) { double d = v[j] - mean; sdv += d * d; }
        sdv = sqrt(sdv / L) + EPS;
        double maxz = 0, kurt = 0, frac3 = 0;
        double vmax = v[0], vmin = v[0];
        for (int j = 0; j < L; j++) {
            double zz = (v[j] - mean) / sdv, az = fabs(zz);
            if (az > maxz) maxz = az;
            kurt += zz * zz * zz * zz;
            if (az > 3.0) frac3 += 1.0;
            if (v[j] > vmax) vmax = v[j];
            if (v[j] < vmin) vmin = v[j];
        }
        kurt /= L; frac3 /= L;
        double mad1 = 0, maxd1 = 0, e1 = 0, acn = 0;
        double mad2 = 0, maxd2 = 0, e2 = 0;
        double prev1 = 0, prev2 = 0;
        for (int j = 0; j < L - 1; j++) {
            double d = v[j + 1] - v[j], a = fabs(d);
            mad1 += a; if (a > maxd1) maxd1 = a;
            e1 += d * d;
            if (j > 0) acn += prev1 * d;
            prev1 = d;
            if (j < L - 2) {
                double d2 = v[j + 2] - 2.0 * v[j + 1] + v[j], a2 = fabs(d2);
                mad2 += a2; if (a2 > maxd2) maxd2 = a2;
                e2 += d2 * d2;
            }
        }
        mad1 /= L - 1; mad2 /= L - 2 > 0 ? L - 2 : 1;
        double ac = acn / (e1 + EPS);
        double hf = e2 / (e1 + EPS);
        double split = 0;
        double cl = 0;
        for (int s = 1; s < L; s++) {
            cl += v[s - 1];
            double tot = 0;
            for (int j = 0; j < L; j++) tot += v[j];
            double ml = cl / s, mr = (tot - cl) / (L - s);
            double d = fabs(ml - mr);
            if (d > split) split = d;
        }
        int q = L / 4;
        double segmin = 1e300, segmax = -1e300;
        for (int g = 0; g < 4 && q > 0; g++) {
            double sm = 0;
            for (int j = g * q; j < (g + 1) * q && j < L; j++) sm += v[j];
            sm /= q;
            if (sm < segmin) segmin = sm;
            if (sm > segmax) segmax = sm;
        }
        double f[MAXF];
        int fi = 0;
        f[fi++] = mean; f[fi++] = sdv; f[fi++] = vmax; f[fi++] = vmin;
        f[fi++] = maxz;
        f[fi++] = mad1; f[fi++] = maxd1;
        f[fi++] = mad2; f[fi++] = maxd2;
        f[fi++] = ac; f[fi++] = hf; f[fi++] = kurt; f[fi++] = frac3;
        f[fi++] = split;
        f[fi++] = q > 0 ? segmax - segmin : 0.0;
        if (fi != nf) { fprintf(stderr, "feature count mismatch\n"); return 3; }
        for (int j = 0; j < nf; j++) f[j] = (f[j] - (double)mu[j]) / ((double)sd[j] + EPS);
        int best = 0;
        double bests = -1e300;
        for (int c = 0; c < C; c++) {
            double s = (double)b[c];
            const float *wc = W + (long)c * nf;
            for (int j = 0; j < nf; j++) s += (double)wc[j] * f[j];
            if (s > bests) { bests = s; best = c; }
        }
        out1 = (unsigned char)best;
        put_rec(stdout, &out1, 1);
    }
    return 0;
}
```