```hypothesis
Family: label-specdet — a spectral + robust-residual feature detector with a linear head, for fixed-size ordinal byte windows.
Why: the anomalies are structured (single spike ±8sd, level shift +6sd, frequency change), so hand features separate them far better than a linear model on raw bytes (label-linear): max/second-max deviation from a 3-point median catches spikes; max prefix/suffix mean split catches level shifts; DFT magnitudes at k=1..8, trend-residual RMS, and deviation from a 5-point median catch frequency changes. The head is plain full-batch logistic regression on standardized features (deterministic, no RNG, seconds to train). Inference is ~19 short dot products over 64 doubles per item, far cheaper than any table/MLP family.
Result showing failure: if dev accuracy of this family is ≤ label-linear's (or not clearly above the majority floor while being slower), the features are not capturing the injected anomaly types and the family should be dropped.
```

```python
"""label-specdet: spectral + robust-residual features + linear logistic head for the anomaly card.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG, full batch)
Weights format: int32 magic 0x53504543, d, F, C; float32 mu[F], sd[F], W[C][F], b[C].
infer.c recomputes the same features (see FREQS=8 plus 8 time-domain stats) and takes the argmax class."""
import json, math, struct, sys

import numpy as np

D = 64            # card input length
NF = 16           # number of features (8 DFT mags + 8 time stats)
LR, L2, STEPS = 0.05, 1e-4, 1500


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    z = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n, d = z.shape
    idx = np.arange(d)
    feats = []
    # 0..7: DFT magnitudes at k=1..8 cycles/window (frequency-change signal)
    for k in range(1, 9):
        ang = 2.0 * np.pi * k * idx / d
        feats.append(np.hypot(z @ np.cos(ang), z @ np.sin(ang)))
    # 8,9: largest and second-largest deviation from a 3-point median (spike)
    zp = np.concatenate([z[:, :1], z, z[:, -1:]], axis=1)
    med3 = np.median(np.stack([zp[:, :-2], zp[:, 1:-1], zp[:, 2:]], axis=-1), axis=-1)
    sdev = np.sort(np.abs(z - med3), axis=1)
    feats.append(sdev[:, -1])
    feats.append(sdev[:, -2])
    # 10: max prefix/suffix mean difference over cut points (level shift)
    best = np.zeros(n)
    for cut in range(8, 57, 8):
        best = np.maximum(best, np.abs(z[:, cut:].mean(1) - z[:, :cut].mean(1)))
    feats.append(best)
    # 11: RMS residual after removing a linear trend
    tc = idx - d / 2.0
    a = (z @ tc) / (tc @ tc)
    resid = z - a[:, None] * tc
    feats.append(np.sqrt((resid ** 2).mean(1)))
    # 12: mean deviation from a 5-point median (high-frequency / frequency-change energy)
    zp5 = np.concatenate([np.repeat(z[:, :1], 2, 1), z, np.repeat(z[:, -1:], 2, 1)], axis=1)
    med5 = np.median(np.stack([zp5[:, i:i + d] for i in range(5)], axis=-1), axis=-1)
    feats.append(np.abs(z - med5).mean(1))
    # 13: std, 14: mean |first difference|, 15: max |second difference|
    feats.append(z.std(1))
    feats.append(np.abs(np.diff(z, axis=1)).mean(1))
    d2 = z[:, 2:] - 2.0 * z[:, 1:-1] + z[:, :-2]
    feats.append(np.abs(d2).max(1))
    return np.stack(feats, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == D
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0.0] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    n = len(Z)
    # full-batch softmax logistic regression with Adam; zero init => fully deterministic
    W = np.zeros((C, NF), np.float64)
    b = np.zeros(C, np.float64)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    Y = np.eye(C)[y]
    for t in range(1, STEPS + 1):
        S = Z @ W.T + b
        S -= S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gW = G.T @ Z + L2 * W
        gb = G.sum(0)
        for p, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x53504543, D, NF, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-specdet: ./infer weights.bin in.rec N
 * Recomputes the 16 spectral/robust features per 64-byte window, standardizes them, and
 * emits the argmax class byte. Weights format: see train.py. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define D 64
#define NF 16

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double med5(double *v) { qsort(v, 5, sizeof(double), cmpd); return v[2]; }

static void features(const unsigned char *xb, double *f) {
    double z[D], med3[D], dev[D];
    for (int i = 0; i < D; i++) z[i] = (double)xb[i] / 255.0 * 8.0 - 4.0;
    for (int k = 1; k <= 8; k++) {
        double sc = 0.0, ss = 0.0;
        for (int i = 0; i < D; i++) {
            double ang = 2.0 * M_PI * k * i / D;
            sc += z[i] * cos(ang);
            ss += z[i] * sin(ang);
        }
        f[k - 1] = sqrt(sc * sc + ss * ss);
    }
    for (int i = 0; i < D; i++) {
        int lo = i > 0 ? i - 1 : 0, hi = i < D - 1 ? i + 1 : D - 1;
        double t[3] = {z[lo], z[i], z[hi]};
        qsort(t, 3, sizeof(double), cmpd);
        med3[i] = t[1];
        dev[i] = fabs(z[i] - med3[i]);
    }
    double m1 = dev[0], m2 = -1.0;
    for (int i = 1; i < D; i++) {
        if (dev[i] > m1) { m2 = m1; m1 = dev[i]; }
        else if (dev[i] > m2) { m2 = dev[i]; }
    }
    f[8] = m1; f[9] = m2 < 0.0 ? 0.0 : m2;
    double best = 0.0;
    for (int cut = 8; cut <= 56; cut += 8) {
        double l = 0.0, r = 0.0;
        for (int i = 0; i < cut; i++) l += z[i];
        for (int i = cut; i < D; i++) r += z[i];
        double dif = fabs(r / (D - cut) - l / cut);
        if (dif > best) best = dif;
    }
    f[10] = best;
    double stc = 0.0, sstc = 0.0, sz = 0.0, szt = 0.0;
    for (int i = 0; i < D; i++) {
        double tc = i - D / 2.0;
        stc += tc * tc; sstc += tc * tc * tc * tc; /* sstc unused; kept simple */
        sz += z[i]; szt += z[i] * tc;
    }
    (void)sstc;
    double a = szt / stc, mean = sz / D, rr = 0.0, var = 0.0;
    for (int i = 0; i < D; i++) {
        double tc = i - D / 2.0, res = z[i] - a * tc, dm = z[i] - mean;
        rr += res * res; var += dm * dm;
    }
    f[11] = sqrt(rr / D);
    double hf = 0.0;
    for (int i = 0; i < D; i++) {
        int lo = i >= 2 ? i - 2 : 0, hi = i < D - 2 ? i + 2 : D - 1;
        double v[5]; int c = 0;
        for (int j = lo; j <= hi; j++) v[c++] = z[j];
        hf += fabs(z[i] - med5(v));
    }
    f[12] = hf / D;
    f[13] = sqrt(var / D);
    double ad = 0.0, mxd2 = 0.0;
    for (int i = 0; i < D - 1; i++) ad += fabs(z[i + 1] - z[i]);
    f[14] = ad / (D - 1);
    for (int i = 0; i < D - 2; i++) {
        double dd = fabs(z[i + 2] - 2.0 * z[i + 1] + z[i]);
        if (dd > mxd2) mxd2 = dd;
    }
    f[15] = mxd2;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53504543) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d != D || F != NF || C < 1 || C > 256 || nw != 16 + 4L * (3L * F + (long)C * F + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F, *W = sd + F, *b = W + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF], xn[NF], s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        for (int j = 0; j < F; j++) xn[j] = (f[j] - (double)mu[j]) / (double)sd[j];
        int best = 0;
        for (int c = 0; c < C; c++) {
            double sc = (double)b[c];
            const float *w = W + (long)c * F;
            for (int j = 0; j < F; j++) sc += (double)w[j] * xn[j];
            s[c] = sc;
            if (c > 0 && sc > s[best]) best = c;
        }
        unsigned char out = (unsigned char)best;
        if (fwrite(&out, 1, 1, stdout) != 1) { fprintf(stderr, "write failed\n"); return 3; }
    }
    return 0;
}
```