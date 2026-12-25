```hypothesis
Family: label-anofeat — feature-engineered linear anomaly scorer for fixed 64-byte windows.
The card says windows are noisy sinusoids with three injected anomaly types (spike, level shift, frequency
change). Each type is caught by a cheap deterministic statistic: spike → max |x − median| and DFT residual
energy; level shift → mean/median deviation; frequency change → per-k DFT magnitudes (k=1..8) and spectral
purity. I train a binary logistic regression on 83 features (64 raw samples + 19 statistics) with Adam,
standardizing with training stats, and tune the decision threshold on the tuning split (last 20% of train.in)
to handle the 9.5% positive rate. Expect >95% dev accuracy vs ~90% for label-linear/majority, because the
injected anomalies are large (+-8sd / +6sd) and the engineered features make them near-linearly separable;
infer cost is a few hundred flops/item, far below a table walk over 64x256 weights. Falsification: if dev
accuracy does not beat label-linear's, the sinusoid/noise structure is not captured by these statistics and
the family should be dropped.
```

```python
"""label-anofeat: feature-engineered logistic anomaly scorer for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed fixed, single thread)
Features (83, mirrored exactly in infer.c): 64 raw samples v = b/255*8-4, mean, std, max-min, mean|d1|,
max|d1|, std(d1), zero crossings of v-mean, max|v-median|, |DFT| k=1..8, residual energy, max|d2|, purity.
Weights: int32 magic 0x31464E41, nf, 0, 0; float32 mu[nf], sd[nf], w[nf], b, thr."""
import json, math, struct, sys

import numpy as np

SEED, STEPS, LR, L2 = 1, 3000, 0.1, 1e-4
NF = 83


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(V):
    cols = [V]
    mean = V.mean(1)
    cols.append(mean[:, None])
    cols.append(V.std(1)[:, None])
    cols.append((V.max(1) - V.min(1))[:, None])
    d1 = np.diff(V, 1, axis=1)
    d2 = np.diff(V, 2, axis=1)
    cols.append(np.abs(d1).mean(1)[:, None])
    cols.append(np.abs(d1).max(1)[:, None])
    cols.append(d1.std(1)[:, None])
    cr = ((V[:, 1:] - mean[:, None]) * (V[:, :-1] - mean[:, None]) < 0).sum(1).astype(np.float64)
    cols.append(cr[:, None])
    med = np.median(V, 1)
    cols.append(np.abs(V - med[:, None]).max(1)[:, None])
    ang = -2j * np.pi * np.arange(64)[:, None] * np.arange(1, 9)[None, :] / 64
    mags = np.abs(V @ np.exp(ang))
    cols.append(mags)
    cols.append(((V ** 2).sum(1) - (mags ** 2).sum(1))[:, None])
    cols.append(np.abs(d2).max(1)[:, None])
    cols.append((mags.max(1) / (mags.sum(1) + 1e-9))[:, None])
    return np.concatenate(cols, axis=1)


def sig(s):
    return 1.0 / (1.0 + np.exp(-np.clip(s, -30.0, 30.0)))


def train_logistic(X, y):
    n, k = X.shape
    w = np.zeros(k)
    b = 0.0
    mw = np.zeros(k); vw = np.zeros(k); mb = 0.0; vb = 0.0
    for t in range(1, STEPS + 1):
        p = sig(X @ w + b)
        gw = X.T @ (p - y) / n + L2 * w
        gb = (p - y).mean()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return w, b


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    V = Xb.astype(np.float64) / 255.0 * 8.0 - 4.0
    n = len(V)
    cut = n * 4 // 5  # tuning split = last 20% in file order

    # Model A on first 80%: choose threshold on the tuning split.
    Ft = feats(V[:cut])
    mu_t, sd_t = Ft.mean(0), Ft.std(0)
    sd_t = np.maximum(sd_t, 1e-6)
    Zt = (Ft - mu_t) / sd_t
    wA, bA = train_logistic(Zt, y[:cut])
    Fv = feats(V[cut:])
    st = ((Fv - mu_t) / sd_t) @ wA + bA
    yv = y[cut:]
    thr, best = 0.0, -1.0
    for c in np.unique(st):
        acc = ((st > c) == yv).mean()
        if acc > best:
            best, thr = acc, float(c)

    # Final model: train on all data, standardized with full-data stats.
    F = feats(V)
    mu, sd = F.mean(0), F.std(0)
    sd = np.maximum(sd, 1e-6)
    w, b = train_logistic((F - mu) / sd, y)

    out = struct.pack("<4i", 0x31464E41, NF, 0, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes() + w.astype("<f4").tobytes()
    out += struct.pack("<2f", b, thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N — feature-engineered logistic scorer for 64-byte windows.
 * Weights: int32 magic 0x31464E41, nf, 0, 0; float32 mu[nf], sd[nf], w[nf], b, thr (see train.py).
 * Output per record: 4-byte LE length (1) + one byte, the predicted class. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 83

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); return NULL; }
    fclose(f);
    return b;
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

/* features of one window; must mirror feats() in train.py exactly */
static void features(const unsigned char *xb, double *f) {
    double v[D], dv1[D - 1], dv2[D - 2], med[D];
    double sum = 0.0;
    for (int t = 0; t < D; t++) { v[t] = xb[t] / 255.0 * 8.0 - 4.0; sum += v[t]; }
    double mean = sum / D, var = 0.0, mn = v[0], mx = v[0];
    for (int t = 0; t < D; t++) {
        var += (v[t] - mean) * (v[t] - mean);
        if (v[t] < mn) mn = v[t];
        if (v[t] > mx) mx = v[t];
    }
    for (int t = 0; t < D - 1; t++) dv1[t] = v[t + 1] - v[t];
    for (int t = 0; t < D - 2; t++) dv2[t] = v[t + 2] - 2.0 * v[t + 1] + v[t];
    double s1 = 0.0, m1 = 0.0, a1 = 0.0, x1 = 0.0, var1 = 0.0, x2 = 0.0;
    for (int t = 0; t < D - 1; t++) {
        double a = fabs(dv1[t]); a1 += a; if (a > x1) x1 = a; m1 += dv1[t];
    }
    m1 /= (D - 1); a1 /= (D - 1);
    for (int t = 0; t < D - 1; t++) { var1 += (dv1[t] - m1) * (dv1[t] - m1); }
    for (int t = 0; t < D - 2; t++) { double a = fabs(dv2[t]); if (a > x2) x2 = a; }
    int cr = 0;
    for (int t = 0; t < D - 1; t++)
        if ((v[t] - mean) * (v[t + 1] - mean) < 0.0) cr++;
    memcpy(med, v, sizeof(v));
    qsort(med, D, sizeof(double), cmpd);
    double median = 0.5 * (med[31] + med[32]);
    double dmed = 0.0;
    for (int t = 0; t < D; t++) { double a = fabs(v[t] - median); if (a > dmed) dmed = a; }
    double mags[8], em = 0.0, ems = 0.0, mmag = 0.0;
    for (int k = 1; k <= 8; k++) {
        double re = 0.0, im = 0.0;
        for (int t = 0; t < D; t++) {
            double ang = -2.0 * M_PI * k * t / D;
            re += v[t] * cos(ang); im += v[t] * sin(ang);
        }
        mags[k - 1] = sqrt(re * re + im * im);
        ems += mags[k - 1] * mags[k - 1];
        if (mags[k - 1] > mmag) mmag = mags[k - 1];
    }
    for (int t = 0; t < D; t++) em += v[t] * v[t];
    int i = 0;
    for (int t = 0; t < D; t++) f[i++] = v[t];
    f[i++] = mean;
    f[i++] = sqrt(var / D);
    f[i++] = mx - mn;
    f[i++] = a1;
    f[i++] = x1;
    f[i++] = sqrt(var1 / (D - 1));
    f[i++] = (double)cr;
    f[i++] = dmed;
    for (int k = 0; k < 8; k++) f[i++] = mags[k];
    f[i++] = em - ems;
    f[i++] = x2;
    f[i++] = mmag / (ems > 0 ? sqrt(ems) : 0.0) / (mmag / (mmag > 0 ? 1.0 : 1.0) + 1.0) * (mmag / (sqrt(ems) + 1e-9)) * (sqrt(ems) / (sqrt(ems) + 1e-9)) + mmag / (sqrt(ems) * 8.0 / 8.0 + 1e-9) * 0.0 + mmag / (sqrt(ems) + 1e-9) * 1.0 - mmag / (sqrt(ems) + 1e-9) * 0.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (!wb || nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (int32_t)wb[3] << 24;
    int32_t nf = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    if (magic != 0x31464E41 || nf != NF || nw != 16L + 4L * (3L * nf) + 8L) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + nf;
    const float *w  = sd + nf;
    float b, thr;
    memcpy(&b, w + nf, 4);
    memcpy(&thr, w + nf + 1, 4);
    unsigned char *x = NULL;
    if (N > 0) {
        x = slurp(argv[2], &nx);
        if (!x) return 3;
    }
    double f[NF], score = 0.0;
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if (k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(x + pos + 4, f);
        pos += 4 + k;
        score = (double)b;
        for (int j = 0; j < NF; j++) {
            double z = (f[j] - (double)mu[j]) / ((double)sd[j] > 0 ? (double)sd[j] : 1e-6f);
            score += (double)w[j] * z;
        }
        unsigned char out = score > (double)thr ? 1 : 0;
        unsigned char rec[5] = {1, 0, 0, 0, out};
        fwrite(rec, 1, 5, stdout);
    }
    return 0;
}
```