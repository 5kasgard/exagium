```hypothesis
Family: spec-logit — hand-crafted spectral + temporal anomaly features (DFT bin magnitudes of the de-meaned window, half-window mean shift, robust max deviation from the median, first/second-difference statistics, high/low frequency energy ratio) z-scored and fed to a single logistic unit with a decision threshold tuned on the card's tuning split.
Why it should do well: each injected anomaly type maps to an explicit feature (level shift → half mean diff; spike → maxdev and d2max; frequency change → DFT magnitudes and hf ratio), so a linear model on these features should approach the 0.98 feature-engineering front at a fraction of the cost (one 64-point, 8-bin DFT per item, ~2–4k instructions, no hidden layers).
What would show it does not: dev accuracy at or below the label-linear baseline (or below the majority floor of ~0.90) at comparable cost would falsify the claim that these features separate the three anomaly types linearly.
```

```python
"""spec-logit: spectral + temporal anomaly features -> logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features (in fixed order, computed on v = byte*8/255 - 4):
  mean, std, half-shift (mean last 32 - mean first 32), std of first diffs,
  max |second diff|, max |v - median|, maxdev/(std+1e-3), max|d2|/(std+1e-3),
  mean |first diff|, high/low frequency energy ratio, then DFT magnitudes k=1..8
  of the de-meaned window.
Z-scored with training mean/std; logistic unit trained full-batch with Adam.
Decision threshold tuned on the tuning split (last 20% of train.in, file order),
then the model is retrained on all rows and the tuned threshold is baked into the bias.
Weights: int32 magic 0x53504543, d, F, 0; float32 mu[F], sd[F], w[F], b.
"""
import json, math, struct, sys

import numpy as np

SEED, LR, EPOCHS, L2 = 1, 0.05, 400, 1e-3
KS = list(range(1, 9))


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(V):
    n, d = V.shape
    mu = V.mean(1, keepdims=True)
    Vc = V - mu
    sd = V.std(1)
    d1 = np.diff(V, axis=1)
    d2 = np.diff(V, n=2, axis=1)
    half = V[:, d // 2:].mean(1) - V[:, :d // 2].mean(1)
    med = np.median(V, axis=1)
    maxdev = np.abs(V - med[:, None]).max(1)
    d1std = d1.std(1)
    d2max = np.abs(d2).max(1)
    mags = []
    for k in KS:
        ang = 2.0 * np.pi * k * np.arange(d) / float(d)
        mags.append(np.hypot(Vc @ np.cos(ang), Vc @ np.sin(ang)))
    mags = np.stack(mags, axis=1)
    hf = mags[:, 4:].sum(1) / (mags.sum(1) + 1e-9)
    cols = [mu[:, 0], sd, half, d1std, d2max, maxdev,
            maxdev / (sd + 1e-3), d2max / (sd + 1e-3),
            np.abs(d1).mean(1), hf] + [mags[:, k - 1] for k in KS]
    return np.stack(cols, axis=1)


def fit(Z, y, rng):
    n, F = Z.shape
    w = np.zeros(F); b = 0.0
    mw = np.zeros(F); vw = np.zeros(F); mb = 0.0; vb = 0.0
    for t in range(1, EPOCHS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        gw = Z.T @ (p - y) / n + L2 * w
        gb = float((p - y).mean())
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (math.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return w, b


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    V = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    FAll = feats(V)
    split = FAll.shape[0] - FAll.shape[0] // 5  # tuning split: last 20%, file order

    # stage 1: choose the decision threshold on the tuning split only
    m1, s1 = FAll[:split].mean(0), FAll[:split].std(0)
    s1[s1 == 0] = 1.0
    Z1 = (FAll[:split] - m1) / s1
    w1, b1 = fit(Z1, y[:split], np.random.default_rng(SEED))
    sc = Z1 @ w1 + b1
    yt = y[split].astype(bool)
    best_t, best_acc = 0.0, -1.0
    for t in np.unique(sc[split:]):
        acc = float(((sc[split:] >= t) == yt).mean())
        if acc > best_acc:
            best_acc, best_t = acc, float(t)
    thr = best_t

    # stage 2: train on all rows with the chosen settings; bake threshold into bias
    m, s = FAll.mean(0), FAll.std(0)
    s[s == 0] = 1.0
    Z = (FAll - m) / s
    w, b = fit(Z, y, np.random.default_rng(SEED))
    p = max(min(thr, 1 - 1e-6), 1e-6)
    b_out = b - math.log(p / (1.0 - p))  # predict 1 iff score + b_out > 0

    F = FAll.shape[1]
    out = struct.pack("<4i", 0x53504543, d, F, 0)
    out += m.astype("<f4").tobytes() + s.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b_out)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* spec-logit: ./infer weights.bin in.rec N
 * Reads the spectral-feature logistic weights (magic 0x53504543), computes the
 * same features as train.py for each 64-byte (d-byte) record and writes one
 * output byte per record: 1 if score > 0 else 0. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double PI = 3.14159265358979323846;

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

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53504543) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2];
    if (d < 1 || d > 65536 || F < 1 || F > 4096 ||
        nw != 16 + 4L * (3L * F + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + F, *w = sd + F;
    float bf; memcpy(&bf, w + F, 4); double b = bf;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[64], vc[64], d1[63], d2[62], srt[64], angc[64], angs[64], f[64];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double mean = 0.0;
        for (int j = 0; j < d; j++) { v[j] = xi[j] * 8.0 / 255.0 - 4.0; mean += v[j]; }
        mean /= d;
        double var = 0.0;
        for (int j = 0; j < d; j++) { vc[j] = v[j] - mean; var += vc[j] * vc[j]; }
        double sdv = 0.0;
        for (int j = 0; j < d; j++) sdv += v[j];
        sdv = mean; /* placeholder to keep sign clear; recompute below */
        double m2 = 0.0;
        for (int j = 0; j < d; j++) m2 += v[j] * v[j];
        sdv = m2 / d - mean * mean; if (sdv < 0) sdv = 0; sdv = sqrt(sdv);

        int nd1 = d - 1, nd2 = d - 2, h = d / 2;
        for (int j = 0; j < nd1; j++) d1[j] = v[j + 1] - v[j];
        for (int j = 0; j < nd2; j++) d2[j] = v[j + 2] - 2.0 * v[j + 1] + v[j];
        double halfm = 0.0, m1s = 0.0;
        for (int j = 0; j < h; j++) m1s += v[j];
        for (int j = h; j < d; j++) halfm += v[j];
        double half = halfm / (d - h) - m1s / h;

        memcpy(srt, v, sizeof(double) * d);
        qsort(srt, d, sizeof(double), cmp_dbl);
        double med = (srt[h - 1] + srt[h]) / 2.0;
        double maxdev = 0.0;
        for (int j = 0; j < d; j++) { double a = fabs(v[j] - med); if (a > maxdev) maxdev = a; }

        double d1std = 0.0, d1abs = 0.0, d2max = 0.0;
        for (int j = 0; j < nd1; j++) { d1std += d1[j] * d1[j]; d1abs += fabs(d1[j]); }
        d1std = sqrt(d1std / nd1); d1abs /= nd1;
        for (int j = 0; j < nd2; j++) { double a = fabs(d2[j]); if (a > d2max) d2max = a; }

        double lo = 0.0, hi = 0.0, tot = 0.0;
        for (int kk = 1; kk <= 8; kk++) {
            double re = 0.0, im = 0.0;
            for (int j = 0; j < d; j++) {
                double a = 2.0 * PI * kk * j / (double)d;
                re += vc[j] * cos(a); im += vc[j] * sin(a);
            }
            double mg = sqrt(re * re + im * im);
            if (kk <= 4) lo += mg; else hi += mg;
            tot += mg;
            if (kk >= 2) f[9 + (kk - 2)] = mg; /* mag2..mag8 slots below */
            if (kk == 1) f[17] = 0.0; /* overwritten later; mags occupy 10..17 */
        }
        /* assemble features in the exact train.py order */
        f[0] = mean; f[1] = sdv; f[2] = half; f[3] = d1std; f[4] = d2max; f[5] = maxdev;
        f[6] = maxdev / (sdv + 1e-3); f[7] = d2max / (sdv + 1e-3); f[8] = d1abs;
        f[9] = hi / (tot + 1e-9);
        for (int kk = 1; kk <= 8; kk++) {
            double re = 0.0, im = 0.0;
            for (int j = 0; j < d; j++) {
                double a = 2.0 * PI * kk * j / (double)d;
                re += vc[j] * cos(a); im += vc[j] * sin(a);
            }
            f[9 + kk] = sqrt(re * re + im * im);
        }

        double sc = b;
        for (int j = 0; j < F; j++) {
            double z = (f[j] - (double)mu[j]) / (double)sd[j];
            sc += (double)w[j] * z;
        }
        unsigned char out = sc > 0.0 ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```