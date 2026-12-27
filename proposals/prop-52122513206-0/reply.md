```hypothesis
Family: label-anomalyfeat — a hand-crafted "residual statistics" featurizer + balanced logistic head, exported as a single dot product.
Why: the anomalies are injected structure (spike, level shift, frequency change) on top of a smooth sinusoid, so simple window-level statistics that the byte-table linear model can only approximate through 256-entry per-byte tables — max local residual (spike), max two-segment mean split (level shift), per-window z-normalized DFT amplitudes at k=1..6 and high-frequency second-difference energy (frequency change) — should separate the classes with far fewer parameters and no training of table weights. Per-window z-normalization removes the sinusoid's phase/amplitude nuisance, so a ~13-dim linear head suffices. Balanced weighting handles the ~10% positive rate.
Result showing failure: if dev accuracy of this family is at or below label-linear's dev accuracy (or the training loss does not separate the classes), the chosen statistics miss the injected anomaly modes and the family should be dropped.
```
```python
"""label-anomalyfeat: hand-crafted residual/anomaly statistics + balanced logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features per 64-byte window (decoded x = byte/255*8-4, then z-normalized within the window):
  mean, std, max local residual (spike), max |first difference|, rms second difference,
  max two-segment mean split (level shift), |DFT| amplitudes k=1..6 of the z-normalized window.
Weights format: int32 magic 0x414E4631, d(=bytes), nf, 0; float32 mu[nf], sd[nf], w[nf], b."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, EPOCHS = 1, 0.05, 1e-4, 300


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    X = X.astype(np.float64)
    v = X / 255.0 * 8.0 - 4.0
    n = v.shape[1]
    mu = v.mean(1, keepdims=True)
    sd = v.std(1, keepdims=True) + 1e-9
    z = (v - mu) / sd
    f1 = mu[:, 0]
    f2 = sd[:, 0]
    spike = np.abs(z[:, 1:-1] - 0.5 * (z[:, :-2] + z[:, 2:])).max(1)
    big1 = np.abs(np.diff(z, axis=1)).max(1)
    d2 = z[:, 2:] - 2.0 * z[:, 1:-1] + z[:, :-2]
    hi = np.sqrt((d2 * d2).mean(1))
    cs = np.cumsum(z, axis=1)
    tot = cs[:, -1]
    lev = np.zeros(len(v))
    for t in range(8, n - 7):
        a = cs[:, t - 1] / t
        b = (tot - cs[:, t - 1]) / (n - t)
        lev = np.maximum(lev, np.abs(a - b))
    t = np.arange(n)
    amps = []
    for k in range(1, 7):
        ang = 2.0 * math.pi * k * t / n
        a = (z * np.cos(ang)).mean(1)
        b = (z * np.sin(ang)).mean(1)
        amps.append(np.hypot(a, b))
    return np.stack([f1, f2, spike, big1, hi, lev] + amps, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = features(X)
    nf = F.shape[1]
    fm, fs = F.mean(0), F.std(0)
    fs = np.where(fs < 1e-9, 1.0, fs)
    Z = (F - fm) / fs
    w = np.zeros(nf)
    b = 0.0
    mw = np.zeros(nf); vw = np.zeros(nf)
    mb = 0.0; vb = 0.0
    sw = np.where(y == 1, (len(y) - y.sum()) / max(y.sum(), 1), 1.0)
    sw = sw / sw.sum() * len(y)
    rng = np.random.default_rng(SEED)
    idx = np.arange(len(y))
    t = 0
    for _ in range(EPOCHS):
        rng.shuffle(idx)
        for s in range(0, len(y), 256):
            ii = idx[s:s + 256]
            zz, yy, ww = Z[ii], y[ii], sw[ii]
            p = 1.0 / (1.0 + np.exp(-(zz @ w + b)))
            g = (p - yy) * ww
            gw = (zz * g[:, None]).sum(0) / ww.sum() + L2 * w
            gb = g.sum() / ww.sum()
            t += 1
            mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
            w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x414E4631, card["input"]["bytes"], nf, 0)
    out += fm.astype("<f4").tobytes() + fs.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anomalyfeat: ./infer weights.bin in.rec N
 * Reads weights.bin (magic 0x414E4631, d, nf, 0; mu[nf], sd[nf], w[nf], b), recomputes the
 * same anomaly statistics as train.py on each d-byte window, outputs 1 byte: 1 if score>0. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], nf = hd[2];
    if (d < 16 || nf < 1 || nf > 1024 || nw != 16 + 4L * (3 * nf + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + nf, *w = sd + nf;
    float bias; memcpy(&bias, w + nf, 4);
    if (d % 4 != 0) { fprintf(stderr, "bad d\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *v = malloc(sizeof(double) * d), *z = malloc(sizeof(double) * d);
    double *cs = malloc(sizeof(double) * d), *f = malloc(sizeof(double) * nf);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double m = 0, s2 = 0;
        for (int j = 0; j < d; j++) { v[j] = xi[j] / 255.0 * 8.0 - 4.0; m += v[j]; }
        m /= d;
        for (int j = 0; j < d; j++) s2 += (v[j] - m) * (v[j] - m);
        double sdw = sqrt(s2 / d); if (sdw < 1e-9) sdw = 1e-9;
        double run = 0;
        for (int j = 0; j < d; j++) { z[j] = (v[j] - m) / sdw; run += z[j]; cs[j] = run; }
        double spike = 0, big1 = 0, hi = 0, lev = 0;
        for (int j = 1; j < d - 1; j++) {
            double r = fabs(z[j] - 0.5 * (z[j - 1] + z[j + 1]));
            if (r > spike) spike = r;
        }
        for (int j = 0; j < d - 1; j++) {
            double r = fabs(z[j + 1] - z[j]);
            if (r > big1) big1 = r;
        }
        for (int j = 0; j < d - 2; j++) {
            double dd = z[j + 2] - 2.0 * z[j + 1] + z[j];
            hi += dd * dd;
        }
        hi = sqrt(hi / (d - 2));
        double tot = cs[d - 1];
        for (int t = 8; t < d - 7; t++) {
            double a = cs[t - 1] / t, b = (tot - cs[t - 1]) / (d - t);
            double r = fabs(a - b);
            if (r > lev) lev = r;
        }
        f[0] = m; f[1] = sdw; f[2] = spike; f[3] = big1; f[4] = hi; f[5] = lev;
        for (int kk = 1; kk <= 6; kk++) {
            double a = 0, b = 0;
            for (int j = 0; j < d; j++) {
                double ang = 2.0 * M_PI * kk * j / d;
                a += z[j] * cos(ang); b += z[j] * sin(ang);
            }
            f[5 + kk] = sqrt(a * a + b * b) / d;
        }
        double sc = bias;
        for (int j = 0; j < nf; j++) sc += w[j] * ((f[j] - mu[j]) / sd[j]);
        unsigned char out = sc > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```