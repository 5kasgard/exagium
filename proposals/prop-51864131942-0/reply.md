```hypothesis
Family: label-feat-logit — hand-crafted signal-shape features (residuals from moving averages, first/second differences, CUSUM, half-window means, frequency-asymmetry) fed to an L2-regularized softmax regression trained by full-batch gradient descent.
Why: the anomalies are local waveform events (a spike = huge residual vs 7-sample moving average; a level shift = mean/CUSUM asymmetry; a frequency change = elevated second differences and asymmetry of |Δ| between halves). A fixed 64-dim linear model on raw bytes must learn these shapes from scratch, while ~16 scalar features expose them directly; features are computed identically (double, sequential sums) in train.py and infer.c so weights transfer exactly. No RNG, full-batch GD → byte-identical weights.
Falsifier: if dev accuracy of this family does not exceed the label-linear table baseline (or match it at clearly lower per-item cost), the hypothesis is wrong.
```

```python
"""label-feat-logit: hand-crafted waveform-shape features + L2 softmax regression for fixed-size
byte windows (anomaly task). No RNG: full-batch gradient descent, deterministic.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights: int32 magic 0x31525446, nf, C, d; then float64 mu[nf], sd[nf], W[nf*C], b[C].
Feature code in train.py and infer.c is mirrored line-for-line in double precision."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x31525446  # "FTR1"
LR, ITERS, L2 = 0.5, 2000, 1e-4
NF = 16


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(v, d):
    """v: list of floats (one record). Must mirror infer.c exactly."""
    d1 = [v[i + 1] - v[i] for i in range(d - 1)]
    d2 = [d1[i + 1] - d1[i] for i in range(d - 2)]
    r7 = []
    for i in range(d):
        lo = i - 3
        if lo < 0:
            lo = 0
        hi = i + 4
        if hi > d:
            hi = d
        m = 0.0
        for j in range(lo, hi):
            m += v[j]
        r7.append(v[i] - m / (hi - lo))
    r15 = []
    for i in range(d):
        lo = i - 7
        if lo < 0:
            lo = 0
        hi = i + 8
        if hi > d:
            hi = d
        m = 0.0
        for j in range(lo, hi):
            m += v[j]
        r15.append(v[i] - m / (hi - lo))
    mr = sum(r7) / d
    vr = 0.0
    for x in r7:
        vr += (x - mr) * (x - mr)
    sdr = math.sqrt(vr / d)
    cnt = 0
    for x in r7:
        if abs(x) > 2.5 * sdr:
            cnt += 1
    cus = 0.0
    mcus = 0.0
    for x in r7:
        cus += x
        if abs(cus) > mcus:
            mcus = abs(cus)
    m7 = 0.0
    m15 = 0.0
    for i in range(d):
        if abs(r7[i]) > m7:
            m7 = abs(r7[i])
        if abs(r15[i]) > m15:
            m15 = abs(r15[i])
    a1 = 0.0
    for x in d1:
        a1 += abs(x)
    a2 = 0.0
    for x in d2:
        a2 += abs(x)
    h1 = 0.0
    for x in d1[:d // 2]:
        h1 += abs(x)
    h2 = 0.0
    for x in d1[d // 2:]:
        h2 += abs(x)
    s1 = 0.0
    for x in v[:16]:
        s1 += x
    s2 = 0.0
    for x in v[d - 16:]:
        s2 += x
    mean = sum(v) / d
    var = 0.0
    for x in v:
        var += (x - mean) * (x - mean)
    return [
        mean,
        math.sqrt(var / d),
        min(v),
        max(v),
        m7,
        sum(abs(x) for x in r7) / d,
        sdr,
        float(cnt),
        max(abs(x) for x in d1),
        a1 / (d - 1),
        max(abs(x) for x in d2),
        a2 / (d - 2),
        s1 / 16 - s2 / 16,
        mcus,
        h1 / (d // 2) - h2 / (d - d // 2),
        m15,
    ]


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    F = np.zeros((n, NF))
    for i in range(n):
        v = [float(b) for b in X[i]]
        F[i] = features(v, d)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0.0] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((NF, C))
    b = np.zeros(C)
    for _ in range(ITERS):
        S = Z @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(axis=0)
        W -= LR * gW
        b -= LR * gb
    out = struct.pack("<4i", MAGIC, NF, C, d)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W.reshape(-1).astype("<f8").tobytes() + b.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-feat-logit inference: ./infer weights.bin in.rec N
 * Recomputes the same double-precision features as train.py (mirrored loops), then softmax argmax
 * (first max wins). Weights: int32 magic 0x31525446, nf, C, d; float64 mu[nf], sd[nf], W[nf*C], b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MAGIC 0x31525446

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
    if (nw < 16 || *(int32_t *)wb != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nf = ((int32_t *)wb)[1], C = ((int32_t *)wb)[2], d = ((int32_t *)wb)[3];
    if (nf < 1 || nf > 1024 || C < 1 || C > 256 || d < 2 || d > 65536 ||
        nw != 16 + 8L * (2L * nf + (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 16);
    const double *sd = mu + nf;
    const double *W = sd + nf;
    const double *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fe = malloc(sizeof(double) * nf);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *r = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double v[65536];
        for (int j = 0; j < d; j++) v[j] = (double)r[j];
        int nd1 = d - 1, nd2 = d - 2;
        double d1[65536], d2[65536];
        for (int j = 0; j < nd1; j++) d1[j] = v[j + 1] - v[j];
        for (int j = 0; j < nd2; j++) d2[j] = d1[j + 1] - d1[j];
        double r7[65536], r15[65536];
        for (int j = 0; j < d; j++) {
            int lo = j - 3; if (lo < 0) lo = 0;
            int hi = j + 4; if (hi > d) hi = d;
            double m = 0.0;
            for (int t = lo; t < hi; t++) m += v[t];
            r7[j] = v[j] - m / (hi - lo);
        }
        for (int j = 0; j < d; j++) {
            int lo = j - 7; if (lo < 0) lo = 0;
            int hi = j + 8; if (hi > d) hi = d;
            double m = 0.0;
            for (int t = lo; t < hi; t++) m += v[t];
            r15[j] = v[j] - m / (hi - lo);
        }
        double mr = 0.0;
        for (int j = 0; j < d; j++) mr += r7[j];
        mr /= d;
        double vr = 0.0;
        for (int j = 0; j < d; j++) vr += (r7[j] - mr) * (r7[j] - mr);
        double sdr = sqrt(vr / d);
        double cnt = 0.0;
        for (int j = 0; j < d; j++) if (fabs(r7[j]) > 2.5 * sdr) cnt += 1.0;
        double cus = 0.0, mcus = 0.0;
        for (int j = 0; j < d; j++) { cus += r7[j]; if (fabs(cus) > mcus) mcus = fabs(cus); }
        double m7 = 0.0, m15 = 0.0;
        for (int j = 0; j < d; j++) {
            if (fabs(r7[j]) > m7) m7 = fabs(r7[j]);
            if (fabs(r15[j]) > m15) m15 = fabs(r15[j]);
        }
        double a1 = 0.0, a2 = 0.0;
        for (int j = 0; j < nd1; j++) a1 += fabs(d1[j]);
        for (int j = 0; j < nd2; j++) a2 += fabs(d2[j]);
        double h1 = 0.0, h2 = 0.0;
        for (int j = 0; j < d / 2; j++) h1 += fabs(d1[j]);
        for (int j = d / 2; j < nd1; j++) h2 += fabs(d1[j]);
        double s1 = 0.0, s2 = 0.0;
        for (int j = 0; j < 16; j++) s1 += v[j];
        for (int j = d - 16; j < d; j++) s2 += v[j];
        double mean = 0.0;
        for (int j = 0; j < d; j++) mean += v[j];
        mean /= d;
        double var = 0.0;
        for (int j = 0; j < d; j++) var += (v[j] - mean) * (v[j] - mean);
        double ar7 = 0.0;
        for (int j = 0; j < d; j++) ar7 += fabs(r7[j]);
        double mx1 = fabs(d1[0]), mx2 = fabs(d2[0]);
        for (int j = 1; j < nd1; j++) if (fabs(d1[j]) > mx1) mx1 = fabs(d1[j]);
        for (int j = 1; j < nd2; j++) if (fabs(d2[j]) > mx2) mx2 = fabs(d2[j]);
        double mn = v[0], mx = v[0];
        for (int j = 1; j < d; j++) { if (v[j] < mn) mn = v[j]; if (v[j] > mx) mx = v[j]; }
        double F[16] = {mean, sqrt(var / d), mn, mx, m7, ar7 / d, sdr, cnt,
                        mx1, a1 / nd1, mx2, a2 / nd2, s1 / 16 - s2 / 16, mcus,
                        h1 / (d / 2) - h2 / (d - d / 2), m15};
        for (int f = 0; f < nf; f++) fe[f] = F[f];
        int best = 0;
        double bs = 0.0;
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int f = 0; f < nf; f++)
                s += (fe[f] - mu[f]) / sd[f] * W[(long)f * C + c];
            if (c == 0 || s > bs) { bs = s; best = c; }
        }
        unsigned char ob = (unsigned char)best;
        put_rec(stdout, &ob, 1);
    }
    return 0;
}
```