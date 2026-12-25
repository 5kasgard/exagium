```hypothesis
Family: label-spectro — hand-crafted spectral + shape features per 64-sample window (DFT amplitudes at k=1..6, max |first diff|, max |second diff|, |mean(first half) - mean(second half)|, std, max |dev from mean|) fed to a weighted logistic regression with a tuned decision threshold.
Why it should do well: the three injected anomaly types map directly onto these features — a spike and level shift blow up the difference/shift/deviation features, a frequency change moves DFT energy from k=1 to higher k. With only ~11 features and 4000 training windows, a linear model on them should beat a raw-byte linear model (label-linear), which must learn the sinusoid structure itself. The 10% positive rate is handled by class weighting plus threshold tuning on the card's tuning split.
What would show it does not: if dev accuracy is at or below the label-linear score (or below majority), the features do not capture the injected anomalies and the family should be dropped.
```

```python
"""label-spectro: spectral + shape features per fixed-size byte window, weighted logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG needed)
Features (on dequantized samples v = x*8/255 - 4):
  DFT amplitude at k=1..6, max|d1|, max|d2|, |mean(first half)-mean(second half)|, std, max|v-mean|.
Weights format: int32 magic 0x31505341, int32 NF, int32 0, int32 0, float32 threshold,
  float32 mu[NF], sd[NF], w[NF], b."""
import json, math, struct, sys

import numpy as np

NF, STEPS, LR, L2 = 11, 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = v.shape[0]
    t = np.arange(v.shape[1], dtype=np.float64)
    F = np.empty((n, NF), dtype=np.float64)
    for k in range(1, 7):
        ang = 2.0 * math.pi * k * t / v.shape[1]
        c, s = v @ np.cos(ang), v @ np.sin(ang)
        F[:, k - 1] = np.sqrt(c * c + s * s) / v.shape[1] * 2.0
    F[:, 6] = np.abs(np.diff(v, axis=1)).max(axis=1)
    F[:, 7] = np.abs(np.diff(v, 2, axis=1)).max(axis=1)
    h = v.shape[1] // 2
    F[:, 8] = np.abs(v[:, :h].mean(1) - v[:, h:].mean(1))
    F[:, 9] = v.std(1)
    F[:, 10] = np.abs(v - v.mean(1, keepdims=True)).max(1)
    return F


def fit(F, y):
    mu, sd = F.mean(0), F.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (F - mu) / sd
    pw = max(1.0, (y == 0).sum()) / max(1, (y == 1).sum())
    sw = 1.0 + (pw - 1.0) * y
    sw = sw / sw.sum()
    w = np.zeros(NF)
    b = 0.0
    mw = np.zeros(NF); vw = np.zeros(NF); mb = vb = 0.0
    for t in range(1, STEPS + 1):
        z = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-z))
        g = (p - y) * sw
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return mu, sd, w, b


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    n = len(y)
    nfit = n - n // 5  # tune on last 20% (file order)
    mu, sd, w, b = fit(F[:nfit], y[:nfit])
    z = ((F[nfit:] - mu) / sd) @ w + b
    p = 1.0 / (1.0 + np.exp(-z))
    best_thr, best_acc = 0.5, -1.0
    for thr in np.arange(0.05, 0.96, 0.01):
        acc = ((p > thr).astype(np.int64) == y[nfit:].astype(np.int64)).mean()
        if acc > best_acc:
            best_acc, best_thr = acc, float(thr)
    mu, sd, w, b = fit(F, y)  # retrain on all train data
    out = struct.pack("<4i", 0x31505341, NF, 0, 0)
    out += struct.pack("<f", best_thr)
    for arr in (mu, sd, w):
        out += arr.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-spectro inference: ./infer weights.bin in.rec N
 * Recomputes the 11 spectral/shape features per 64-byte window, z-scores with
 * stored stats, applies logistic, thresholds at the stored threshold.
 * Weights: magic 0x31505341, NF, 0, 0, float32 thr, mu[NF], sd[NF], w[NF], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 11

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
    if (nw != 16 + 4 + 4 * 3 * NF + 4 || *(int32_t *)wb != 0x31505341) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf = *(int32_t *)(wb + 4);
    if (nf != NF) { fprintf(stderr, "bad feature count\n"); return 3; }
    float thr = *(float *)(wb + 16);
    const float *mu = (const float *)(wb + 20);
    const float *sd = mu + NF, *w = sd + NF;
    float bias = *(const float *)(w + NF);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double v[64], F[NF];
        for (int t = 0; t < 64; t++) v[t] = xi[t] * (8.0 / 255.0) - 4.0;
        for (int kk = 1; kk <= 6; kk++) {
            double c = 0.0, s = 0.0;
            for (int t = 0; t < 64; t++) {
                double ang = 2.0 * M_PI * kk * t / 64.0;
                c += v[t] * cos(ang);
                s += v[t] * sin(ang);
            }
            F[kk - 1] = sqrt(c * c + s * s) / 64.0 * 2.0;
        }
        double m1 = fabs(v[1] - v[0]), mx1 = m1;
        for (int t = 2; t < 64; t++) { m1 = fabs(v[t] - v[t - 1]); if (m1 > mx1) mx1 = m1; }
        F[6] = mx1;
        double mx2 = fabs(v[2] - 2.0 * v[1] + v[0]);
        for (int t = 3; t < 64; t++) {
            m1 = fabs(v[t] - 2.0 * v[t - 1] + v[t - 2]);
            if (m1 > mx2) mx2 = m1;
        }
        F[7] = mx2;
        double mean = 0.0;
        for (int t = 0; t < 64; t++) mean += v[t];
        mean /= 64.0;
        double mh = 0.0, sh = 0.0;
        for (int t = 0; t < 32; t++) { mh += v[t]; sh += v[t + 32]; }
        F[8] = fabs(mh - sh) / 32.0;
        double var = 0.0, dev = 0.0;
        for (int t = 0; t < 64; t++) { double d = v[t] - mean; var += d * d; if (fabs(d) > dev) dev = fabs(d); }
        F[9] = sqrt(var / 64.0);
        F[10] = dev;
        double z = (double)bias;
        for (int j = 0; j < NF; j++) {
            double s = (double)sd[j]; if (s <= 0.0) s = 1.0;
            z += (double)w[j] * (F[j] - (double)mu[j]) / s;
        }
        double p = 1.0 / (1.0 + exp(-z));
        out = p > (double)thr ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```