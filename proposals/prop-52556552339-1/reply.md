```hypothesis
Family: label-featlr — hand-crafted time-series anomaly features + L2 logistic regression.
The three injected anomaly types (spike, level shift, frequency change) are exactly what simple
per-window statistics capture: max/mean of first and second differences (spike edges), difference
of half-window means (level shift), and per-half zero-crossing counts / segment stats (frequency
change). Raw-byte linear models (label-linear) must learn these as slow linear byte tables and
cannot express |second difference| or half-mean contrasts, so a 24-feature linear model should
beat it on dev accuracy at far lower inference cost (a few dozen flops per item vs 64 table adds
over H hidden units). Risk: if the sinusoid phase/amplitude varies so much that normal windows
already produce feature values overlapping anomalous ones, feature-LR accuracy will sit at or
below label-linear's; that result would show the family does not help here.
```

```python
"""label-featlr: hand-crafted time-series anomaly features + L2 logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG, single thread)
Features per 64-sample window (converted back to signal units s = byte*8/255 - 4): mean, std,
max/mean |first diff|, max/mean |second diff|, half-window mean contrast (+abs), half stds,
zero-crossing counts (whole / halves), max & mean |residual from 5-point moving average|,
4 segment means and stds, mean of top-3 |second diff|.  Standardized, full-batch GD.
Weights format: int32 magic 0x464C5231 ("FLR1"), d, F, C; float64 mu[F], sd[F], W[C][F], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x464C5231
ITERS, LR, L2 = 4000, 0.5, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = x.shape
    h = d // 2
    d1 = np.abs(np.diff(x, axis=1))
    d2 = np.abs(np.diff(x, 2, axis=1))
    m1 = x[:, :h].mean(1); m2 = x[:, h:].mean(1)
    s1 = x[:, :h].std(1); s2 = x[:, h:].std(1)
    z = x - x.mean(1, keepdims=True)
    sb = np.signbit(z)
    zc = np.diff(sb.astype(np.int8), axis=1) != 0
    # centered 5-point moving average residual
    c = np.cumsum(x, axis=1)
    sm5 = (c[:, 4:] - np.concatenate([np.zeros((n, 1)), c[:, :-4]], axis=1)) / 5.0
    res = x[:, 2:-2] - sm5
    seg = x.reshape(n, 4, d // 4)
    cols = [
        x.mean(1), x.std(1),
        d1.max(1), d2.max(1), d1.mean(1), d2.mean(1),
        m1 - m2, np.abs(m1 - m2), s1, s2,
        zc.sum(1).astype(np.float64), zc[:, :h - 1].sum(1), zc[:, h - 1:].sum(1),
        np.abs(res).max(1), np.abs(res).mean(1),
        seg.mean(2).reshape(n, 4).T.T.reshape(n, 4),
        seg.std(2).reshape(n, 4),
    ]
    top3 = np.sort(d2, axis=1)[:, -3:].mean(1)
    cols.append(top3)
    return np.stack([c if c.ndim == 2 else c[:, None] for c in cols], axis=1) if False else np.column_stack(
        [c.reshape(n, -1) for c in cols] + [top3[:, None]])


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F0 = feats(X[:1]).shape[1]
    Zr = feats(X)
    n, F = Zr.shape
    assert F == F0
    mu = Zr.mean(0); sd = Zr.std(0); sd[sd == 0] = 1.0
    Z = (Zr - mu) / sd
    Y = np.zeros((n, C)); Y[np.arange(n), y] = 1.0
    W = np.zeros((C, F)); b = np.zeros(C)
    for it in range(ITERS):
        S = Z @ W.T + b
        S -= S.max(1, keepdims=True)
        P = np.exp(S); P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        W -= LR * (G.T @ Z + L2 * W)
        b -= LR * G.sum(0)
        LR *= 0.9995
    out = struct.pack("<4i", MAGIC, X.shape[1], F, C)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W.astype("<f8").tobytes() + b.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlr: ./infer weights.bin in.rec N — hand-crafted features + linear scorer.
 * Weights: int32 magic 0x464C5231, d, F, C; float64 mu[F], sd[F], W[C][F], b[C].
 * Output per input record: one byte, the argmax class (first max wins). */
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
    if (nw < 16 || memcmp(wb, "FLR1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4]; memcpy(hd, wb, 16);
    int d = hd[1], F = hd[2], C = hd[3];
    if (d < 8 || F < 1 || C < 1 || C > 256 ||
        nw != 16L + 8L * (2L * F + (long)F * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 16), *sd = mu + F, *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *s = malloc(sizeof(double) * d);
    double *f = malloc(sizeof(double) * F);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) s[j] = xi[j] * (8.0 / 255.0) - 4.0;
        int h = d / 2, q = d / 4;
        double mean = 0; for (int j = 0; j < d; j++) mean += s[j]; mean /= d;
        double var = 0; for (int j = 0; j < d; j++) var += (s[j] - mean) * (s[j] - mean); var /= d;
        double std = sqrt(var);
        double maxd1 = 0, sumd1 = 0, maxd2 = 0, sumd2 = 0;
        for (int j = 0; j + 1 < d; j++) { double v = fabs(s[j + 1] - s[j]); if (v > maxd1) maxd1 = v; sumd1 += v; }
        for (int j = 0; j + 2 < d; j++) { double v = fabs(s[j + 2] - 2 * s[j + 1] + s[j]); if (v > maxd2) maxd2 = v; sumd2 += v; }
        double m1 = 0, m2 = 0, v1 = 0, v2 = 0;
        for (int j = 0; j < h; j++) m1 += s[j]; m1 /= h;
        for (int j = h; j < d; j++) m2 += s[j]; m2 /= (d - h);
        for (int j = 0; j < h; j++) v1 += (s[j] - m1) * (s[j] - m1); v1 /= h;
        for (int j = h; j < d; j++) v2 += (s[j] - m2) * (s[j] - m2); v2 /= (d - h);
        int zc = 0, zc1 = 0, zc2 = 0;
        for (int j = 0; j + 1 < d; j++) {
            int a = s[j] < mean, bb = s[j + 1] < mean;
            if (a != bb) { zc++; if (j + 1 < h) zc1++; else zc2++; }
        }
        /* centered 5-point moving average residual */
        double maxres = 0, sumres = 0; int nres = d - 4;
        for (int j = 0; j < nres; j++) {
            double a = (s[j] + s[j + 1] + s[j + 2] + s[j + 3] + s[j + 4]) / 5.0;
            double r = fabs(s[j + 2] - a);
            if (r > maxres) maxres = r; sumres += r;
        }
        double top3 = 0;
        { /* top-3 |second diff| via 3 running maxima */
            double t1 = 0, t2 = 0, t3 = 0;
            for (int j = 0; j + 2 < d; j++) {
                double v = fabs(s[j + 2] - 2 * s[j + 1] + s[j]);
                if (v > t1) { t3 = t2; t2 = t1; t1 = v; } else if (v > t2) { t3 = t2; t2 = v; } else if (v > t3) t3 = v;
            }
            top3 = (t1 + t2 + t3) / 3.0;
        }
        int p = 0;
        f[p++] = mean; f[p++] = std; f[p++] = maxd1; f[p++] = maxd2;
        f[p++] = sumd1 / (d - 1); f[p++] = sumd2 / (d - 2 > 0 ? d - 2 : 1);
        f[p++] = m1 - m2; f[p++] = fabs(m1 - m2); f[p++] = sqrt(v1); f[p++] = sqrt(v2);
        f[p++] = (double)zc; f[p++] = (double)zc1; f[p++] = (double)zc2;
        f[p++] = maxres; f[p++] = sumres / (nres > 0 ? nres : 1);
        for (int g = 0; g < 4; g++) {
            double sm = 0; for (int j = g * q; j < (g + 1) * q; j++) sm += s[j]; sm /= q; f[p++] = sm;
        }
        for (int g = 0; g < 4; g++) {
            double sv = 0; for (int j = g * q; j < (g + 1) * q; j++) sv += (s[j] - f[p - 4 + g]) * (s[j] - f[p - 4 + g]);
            f[p++] = sqrt(sv / q);
        }
        f[p++] = top3;
        if (p != F) { fprintf(stderr, "feature count mismatch\n"); return 3; }
        double sc[256]; int best = 0;
        for (int c = 0; c < C; c++) {
            double t = b[c];
            for (int j = 0; j < F; j++) {
                double z = (f[j] - mu[j]) / sd[j];
                t += W[(long)c * F + j] * z;
            }
            sc[c] = t;
            if (c > 0 && sc[c] > sc[best]) best = c;
        }
        unsigned char ob = (unsigned char)best;
        put_rec(stdout, &ob, 1);
    }
    return 0;
}
```