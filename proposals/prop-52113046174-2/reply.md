```hypothesis
Family: label-residfeat — detrend + residual-shape features + logistic head, tuned for injected anomalies.
Each 64-sample window is detrended by a least-squares line; the residual's shape statistics (max/σ, half-mean
shift, lag-1 autocorrelation, second-difference peak, half-SD log-ratio, |Δ| stats, tail fraction) separate the
three anomaly types from clean noisy sinusoids: spikes ⇒ huge max/σ, level shifts ⇒ half-mean jump, frequency
changes ⇒ structured correlated residual (high autocorr / second-difference energy). A small weighted logistic
regression on ~8 standardized features with a decision threshold chosen on the tuning split (last 20% of
train.in) should beat label-linear (which must learn these shapes from 64 raw byte tables) at a fraction of the
inference cost (a few hundred flops/item vs 64×2 table lookups + dot). Failure mode: if the residual features
miss frequency-change cases or the byte quantization breaks them, dev accuracy would fall to/below the
majority/label-linear level; then this family is not useful.
```

```python
"""label-residfeat: detrend + residual-shape features + logistic head for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 7, single thread)
Features are computed on float samples v = x*8/255-4 after a least-squares line fit; residual stats capture
spikes, level shifts and frequency changes. Weighted logistic regression (Adam, full batch); the decision
threshold is picked on the tuning split (last 20% of train.in, file order), then the model is refit on all data.
Weights format: int32 magic 0x46525341, int32 d, int32 nfeat; float32 threshold, mean[n], sd[n], w[n], bias."""
import json, struct, sys

import numpy as np

SEED, ITERS, LR, L2 = 7, 4000, 0.05, 1e-3
NF = 8
MAGIC = 0x46525341


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    n, d = X.shape
    t = np.arange(d, dtype=np.float64) - (d - 1) / 2.0
    st = (t * t).sum()
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    mv = v.mean(axis=1, keepdims=True)
    slope = ((v - mv) * t).sum(axis=1) / st
    r = v - (mv + slope[:, None] * t)
    sd = np.sqrt((r * r).mean(axis=1)) + 1e-6
    F = np.empty((n, NF))
    F[:, 0] = np.abs(r).max(axis=1) / sd
    m1 = r[:, :32].mean(axis=1); m2 = r[:, 32:].mean(axis=1)
    F[:, 1] = np.abs(m1 - m2) / (sd * 0.25)
    F[:, 2] = np.abs((r[:, 1:] * r[:, :-1]).sum(axis=1) / (d - 1) / (sd * sd))
    d2 = r[:, 2:] - 2 * r[:, 1:-1] + r[:, :-2]
    F[:, 3] = np.abs(d2).max(axis=1) / (sd * 2.449)
    s1 = np.sqrt((r[:, :32] ** 2).mean(axis=1)) + 1e-6
    s2 = np.sqrt((r[:, 32:] ** 2).mean(axis=1)) + 1e-6
    F[:, 4] = np.abs(np.log(s1) - np.log(s2))
    dr = np.abs(np.diff(r, axis=1))
    F[:, 5] = dr.sum(axis=1) / ((d - 1) * sd)
    F[:, 6] = dr.max(axis=1) / sd
    F[:, 7] = (np.abs(r) > 3.0 * sd[:, None]).mean(axis=1)
    return F


def fit_logistic(Fs, y, wpos):
    n, k = Fs.shape
    mu, sd = Fs.mean(0), Fs.std(0) + 1e-6
    Z = (Fs - mu) / sd
    w = np.zeros(k); b = 0.0
    mw = np.zeros(k); vw = np.zeros(k); mb = vb = 0.0
    sw = np.where(y == 1, wpos, 1.0)
    sws = sw.sum()
    for it in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = (p - y) * sw
        gw = Z.T @ g / sws + L2 * w
        gb = g.sum() / sws
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** it)) / (np.sqrt(vw / (1 - 0.999 ** it)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** it)) / (np.sqrt(vb / (1 - 0.999 ** it)) + 1e-8)
    return mu, sd, w, b


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    n = len(y)
    n_tune = n // 5
    Fi, yi = F[:n - n_tune], y[:n - n_tune]
    npos = max((yi == 1).sum(), 1)
    wpos = min((len(yi) - npos) / npos, 9.0)
    mu, sd, w, b = fit_logistic(Fi, yi, wpos)
    p_tune = 1.0 / (1.0 + np.exp(-(((F[n - n_tune:] - mu) / sd) @ w + b)))
    yt = y[n - n_tune:]
    best_thr, best_acc = 0.5, -1.0
    for thr in np.linspace(0.01, 0.99, 99):
        acc = ((p_tune >= thr).astype(np.float64) == yt).mean()
        if acc > best_acc:
            best_acc, best_thr = acc, float(thr)
    mu, sd, w, b = fit_logistic(F, y, wpos)
    out = struct.pack("<2i", MAGIC, 64) + struct.pack("<i", NF)
    out += struct.pack("<f", best_thr)
    for arr in (mu, sd, w):
        out += arr.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-residfeat: ./infer weights.bin in.rec N
 * Features mirror train.py exactly (double precision): line-fit residual shape stats of the 64 bytes,
 * standardized, logistic score vs stored threshold. Output record = 1 byte, the class (0/1). */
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

#define NF 8

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, nf;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&nf, wb + 8, 4);
    if (magic != 0x46525341 || nf != NF || d != 64 ||
        nw != 12L + 4L * (1 + 3L * NF + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    float thr_f, bias_f;
    const float *mu = (const float *)(wb + 12), *sd = mu + NF, *w = sd + NF;
    memcpy(&thr_f, w + NF, 4); memcpy(&bias_f, w + NF + 1, 4);
    double thr = thr_f, bias = bias_f;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[64], r[64], F[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double mv = 0.0;
        for (int j = 0; j < 64; j++) { v[j] = xi[j] * (8.0 / 255.0) - 4.0; mv += v[j]; }
        mv /= 64.0;
        double st = 0.0, sv = 0.0;
        for (int j = 0; j < 64; j++) { double t = j - 31.5; st += t * t; sv += (v[j] - mv) * t; }
        double slope = sv / st;
        double ss = 0.0, fmax = 0.0;
        for (int j = 0; j < 64; j++) {
            r[j] = v[j] - (mv + slope * (j - 31.5));
            ss += r[j] * r[j];
            double a = fabs(r[j]); if (a > fmax) fmax = a;
        }
        double sdv = sqrt(ss / 64.0) + 1e-6;
        double m1 = 0, m2 = 0, s1 = 0, s2 = 0;
        for (int j = 0; j < 32; j++) { m1 += r[j]; s1 += r[j] * r[j]; }
        for (int j = 32; j < 64; j++) { m2 += r[j]; s2 += r[j] * r[j]; }
        m1 /= 32.0; m2 /= 32.0;
        double sd1 = sqrt(s1 / 32.0) + 1e-6, sd2 = sqrt(s2 / 32.0) + 1e-6;
        double ac = 0.0;
        for (int j = 1; j < 64; j++) ac += r[j] * r[j - 1];
        ac = fabs(ac / 63.0 / (sdv * sdv));
        double d2max = 0.0;
        for (int j = 2; j < 64; j++) {
            double a = fabs(r[j] - 2 * r[j - 1] + r[j - 2]);
            if (a > d2max) d2max = a;
        }
        double dad = 0.0, dmax = 0.0, tail = 0.0;
        for (int j = 1; j < 64; j++) {
            double a = fabs(r[j] - r[j - 1]);
            dad += a; if (a > dmax) dmax = a;
        }
        for (int j = 0; j < 64; j++) if (fabs(r[j]) > 3.0 * sdv) tail += 1.0;
        F[0] = fmax / sdv;
        F[1] = fabs(m1 - m2) / (sdv * 0.25);
        F[2] = ac;
        F[3] = d2max / (sdv * 2.449);
        F[4] = fabs(log(sd1) - log(sd2));
        F[5] = dad / (63.0 * sdv);
        F[6] = dmax / sdv;
        F[7] = tail / 64.0;
        double z = bias;
        for (int f = 0; f < NF; f++) z += ((F[f] - mu[f]) / sd[f]) * w[f];
        double p = 1.0 / (1.0 + exp(-z));
        unsigned char out = p >= thr ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```