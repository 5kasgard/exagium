```hypothesis
Family: label-fourier — a handcrafted signal-processing feature extractor + logistic head, for fixed-length waveform windows.
The three anomaly types are spectral/structural: an injected ±8sd spike makes the max second difference huge; a level shift makes the second-half minus first-half mean large; a frequency change leaves large residual energy after subtracting the dominant DFT sinusoid, and shifts the residual-energy balance between halves. 23 cheap features (moments, max diffs, log amplitudes of DFT bins k=1..16, dominant-sinusoid residual stats) should separate the classes far better than a linear model over raw byte tables, at similar inference cost.
Falsified if: dev accuracy does not beat the label-linear candidate (or at least match it with fewer instructions/item); in particular if residual/spectral features are no better than raw pixel-logistic.
Deterministic: fixed feature definitions, seed 1, single-thread numpy; train twice gives byte-identical weights.
```

```python
"""label-fourier: handcrafted waveform features (moments, DFT spectrum, dominant-sinusoid residual)
+ logistic regression, for fixed-size byte waveform windows (anomaly task).
python3 -s -P train.py card.json train.in train.key weights.bin   (seed 1, single thread, deterministic)
Weights: int32 magic 0x46414E31 ('FAN1'), nf; float32 mu[nf], sd[nf], W[nf], b."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, EPOCHS, BATCH = 1, 0.05, 1e-3, 300, 128
NKF = 16  # DFT bins k=1..NKF


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats_row(v, d, t):
    """v: float64 length d; t: arange(d). Returns feature vector (float64)."""
    h = d // 2
    mean = v.mean()
    half = v[h:].mean() - v[:h].mean()
    std = v.std()
    d1 = np.diff(v)
    maxd1 = np.abs(d1).max() if len(d1) else 0.0
    d2 = v[2:] - 2.0 * v[1:-1] + v[:-2]
    maxd2 = np.abs(d2).max() if len(d2) else 0.0
    amps = np.empty(NKF)
    cs = []
    for i, k in enumerate(range(1, NKF + 1)):
        c = np.cos(2.0 * math.pi * k * t / d)
        s = np.sin(2.0 * math.pi * k * t / d)
        a = 2.0 * (v @ c) / d
        b = 2.0 * (v @ s) / d
        amps[i] = math.hypot(a, b)
        cs.append((c, s))
    logamp = np.log(amps + 1e-6)
    kb = int(np.argmax(amps))
    c, s = cs[kb]
    a = 2.0 * (v @ c) / d
    b = 2.0 * (v @ s) / d
    r = v - (a * c + b * s)
    rstd = r.std()
    rmax = np.abs(r).max()
    rhalf = abs(r[h:].std() - r[:h].std())
    return np.array([mean, half, std, maxd1, maxd2, *logamp, rstd, rmax, rhalf])


def features(X, d):
    t = np.arange(d, dtype=np.float64)
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    return np.stack([feats_row(V[i], d, t) for i in range(V.shape[0])])


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = features(X, d)
    n, nf = F.shape
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-8] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    rng = np.random.default_rng(SEED)
    w = np.zeros(nf)
    b = 0.0
    mw = np.zeros(nf); vw = np.zeros(nf); mb = 0.0; vb = 0.0
    tstep = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy = Z[idx], y[idx]
            s = z @ w + b
            # sigmoid
            p = np.empty_like(s)
            pos = s >= 0
            p[pos] = 1.0 / (1.0 + np.exp(-s[pos]))
            e = np.exp(s[~pos])
            p[~pos] = e / (1.0 + e)
            g = (p - yy) / len(yy)
            gw = z.T @ g + L2 * w
            gb = g.sum()
            tstep += 1
            mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
            w -= LR * (mw / (1 - 0.9 ** tstep)) / (np.sqrt(vw / (1 - 0.999 ** tstep)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** tstep)) / (np.sqrt(vb / (1 - 0.999 ** tstep)) + 1e-8)
    out = struct.pack("<2i", 0x46414E31, nf)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fourier: ./infer weights.bin in.rec N
 * Recomputes the same 23 waveform features as train.py (see there), z-scores with stored stats,
 * scores with logistic weights, writes one byte per record (class index). Weights validated. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NKF 16
#define PI 3.14159265358979323846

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
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != 0x46414E31 || nf != 5 + NKF || nw != 8 + 4L * (3 * (long)nf + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 8);
    const float *sd = mu + nf;
    const float *W = sd + nf;
    float b; memcpy(&b, W + nf, 4);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xb = next_rec(x, nx, &pos, &k);
        int d = (int)k;
        if (d < 8) { fprintf(stderr, "item %ld too short\n", i); return 3; }
        int h = d / 2;
        double v[4096];
        if (d > 4096) { fprintf(stderr, "item %ld too long\n", i); return 3; }
        for (int j = 0; j < d; j++) v[j] = xb[j] * (8.0 / 255.0) - 4.0;
        double mean = 0; for (int j = 0; j < d; j++) mean += v[j]; mean /= d;
        double m1 = 0, m2 = 0;
        for (int j = 0; j < h; j++) m1 += v[j];
        for (int j = h; j < d; j++) m2 += v[j];
        double half = m2 / (d - h) - m1 / h;
        double var = 0; for (int j = 0; j < d; j++) var += (v[j] - mean) * (v[j] - mean);
        var /= d; double std = sqrt(var);
        double maxd1 = 0, maxd2 = 0;
        for (int j = 1; j < d; j++) { double a = fabs(v[j] - v[j-1]); if (a > maxd1) maxd1 = a; }
        for (int j = 2; j < d; j++) { double a = fabs(v[j] - 2*v[j-1] + v[j-2]); if (a > maxd2) maxd2 = a; }
        double amps[NKF], aa[NKF], ab[NKF];
        int kbest = 0;
        for (int q = 0; q < NKF; q++) {
            double kk = q + 1, A = 0, B = 0;
            for (int j = 0; j < d; j++) {
                double ph = 2.0 * PI * kk * j / d;
                A += v[j] * cos(ph); B += v[j] * sin(ph);
            }
            A = 2.0 * A / d; B = 2.0 * B / d;
            aa[q] = A; ab[q] = B;
            amps[q] = hypot(A, B);
            if (amps[q] > amps[kbest]) kbest = q;
        }
        double A = aa[kbest], B = ab[kbest], kk = kbest + 1;
        double rstd = 0, rmax = 0, r1 = 0, r2 = 0;
        for (int j = 0; j < d; j++) {
            double ph = 2.0 * PI * kk * j / d;
            double r = v[j] - (A * cos(ph) + B * sin(ph));
            rstd += r * r; if (fabs(r) > rmax) rmax = fabs(r);
            if (j < h) r1 += r * r; else r2 += r * r;
        }
        rstd = sqrt(rstd / d);
        double rhalf = fabs(sqrt(r2 / (d - h)) - sqrt(r1 / h));
        double F[5 + NKF];
        F[0] = mean; F[1] = half; F[2] = std; F[3] = maxd1; F[4] = maxd2;
        for (int q = 0; q < NKF; q++) F[5 + q] = log(amps[q] + 1e-6);
        F[5 + NKF - 3] = rstd; /* placeholder, overwritten below */
        /* order: ... logamp(16) then rstd, rmax, rhalf occupy last three slots */
        /* recompute: slots 5..20 are logamp, 21=rstd, 22=rmax, 23=rhalf */
        (void)0;
        /* fix last three slots explicitly */
        /* logamp occupied 5..5+NKF-1 = 5..20; now set 21,22,23 */
        F[5 + NKF + 0] = rstd;
        F[5 + NKF + 1] = rmax;
        F[5 + NKF + 2] = rhalf;
        F[5 + NKF - 3] = log(amps[NKF - 3] + 1e-6); /* restore clobbered slot */
        double s = b;
        for (int j = 0; j < nf; j++) {
            double sdv = sd[j] < 1e-8f ? 1.0 : (double)sd[j];
            s += (double)W[j] * ((F[j] - (double)mu[j]) / sdv);
        }
        best = s > 0.0 ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```