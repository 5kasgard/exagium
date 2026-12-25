```hypothesis
Family "label-resid": two-class logistic regression on deterministic statistical features of the decoded
64-sample window (mean, std, range, first/second-difference stats, 12 DFT magnitudes of the mean-centered
signal, and a high/low frequency energy ratio). Raw-byte linear models must waste capacity re-learning
smoothness; these features expose the three anomaly types directly: spikes/level shifts blow up diff and
deviation features, frequency changes move DFT mass across the ratio feature. Cost per item stays tiny
(~20 double-precision features over 64 samples, no per-byte table of 256 entries), so it should beat
label-linear on dev accuracy at lower instructions per item. Failure mode: if logistic on these features
does not exceed linear-table dev accuracy, or matches it only with higher cost, the family does not work.
```
```python
"""label-resid: logistic regression on statistical/spectral features of fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, stdlib+numpy, single thread)
Features (float64, from decoded s = x*8/255 - 4): mean, std, max-min, mean|d1|, max|d1|, mean|d2|, max|d2|,
|DFT_k| for k=1..12 of the mean-centered window, high/low frequency energy ratio. Standardized with train
statistics; L2-regularized class-weighted logistic regression fitted by damped Newton (fixed 30 iters).
Weights file: magic "RSDF", int32 F, float64 mu[F], sd[F], w[F], intercept."""
import json, math, struct, sys

import numpy as np

SEED = 1
LAM = 1e-3
POSW = 2.0
ITERS = 30
NFREQ = 12


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def decode(X):
    return X.astype(np.float64) * (8.0 / 255.0) - 4.0


def feats(S):
    L = S.shape[1]
    D = S - S.mean(axis=1, keepdims=True)
    d1 = np.diff(S, axis=1)
    d2 = np.diff(S, 2, axis=1)
    j = np.arange(L, dtype=np.float64)
    ex = np.exp((-2j * np.pi / L) * np.outer(np.arange(1, NFREQ + 1), j))
    mags = np.abs(D @ ex.T)
    ratio = mags[:, NFREQ // 2:].sum(axis=1) / (mags[:, :NFREQ // 2].sum(axis=1) + 1e-9)
    cols = [S.mean(axis=1), S.std(axis=1), S.max(axis=1) - S.min(axis=1),
            np.abs(d1).mean(axis=1), np.abs(d1).max(axis=1),
            np.abs(d2).mean(axis=1), np.abs(d2).max(axis=1)]
    F = np.column_stack(cols + [mags, ratio])
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    S = decode(X)
    F = feats(S)
    n, nf = F.shape
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = np.concatenate([(F - mu) / sd, np.ones((n, 1))], axis=1)

    sw = np.where(y > 0.5, POSW, 1.0)
    rng = np.random.default_rng(SEED)
    w = np.zeros(nf + 1)
    sws = sw.sum()
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -60, 60)))
        resid = sw * (p - y)
        g = Z.T @ resid / sws + LAM * w
        wp = sw * p * (1.0 - p)
        H = (Z * wp[:, None]).T @ Z / sws + LAM * np.eye(nf + 1)
        try:
            step = np.linalg.solve(H + 1e-9 * np.eye(nf + 1), g)
        except np.linalg.LinAlgError:
            step = g
        w -= step
    rng.permutation(1)  # keep rng touched; state is deterministic regardless

    out = (b"RSDF" + struct.pack("<i", nf)
           + mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
           + w[:nf].astype("<f8").tobytes() + struct.pack("<d", float(w[nf])))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-resid: ./infer weights.bin in.rec N
 * Recomputes the same double-precision features as train.py per 64-byte record and thresholds the
 * standardized linear score. Weights: magic "RSDF", int32 F, float64 mu[F], sd[F], w[F], intercept. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NFREQ 12
#define MAXF 64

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || memcmp(wb, "RSDF", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t F;
    memcpy(&F, wb + 4, 4);
    if (F < 1 || F > MAXF || nw != 12 + 24L * F + 8) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 12);
    const double *sd = mu + F;
    const double *w = sd + F;
    double b;
    memcpy(&b, w + F, 8);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double s[64], D[64], f[MAXF];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        double mean = 0.0;
        for (int t = 0; t < 64; t++) {
            s[t] = xi[t] * (8.0 / 255.0) - 4.0;
            mean += s[t];
        }
        mean /= 64.0;
        double var = 0.0, mn = s[0], mx = s[0];
        for (int t = 0; t < 64; t++) {
            double dv = s[t] - mean;
            var += dv * dv;
            if (s[t] < mn) mn = s[t];
            if (s[t] > mx) mx = s[t];
        }
        double sdv = sqrt(var / 64.0);
        double a1 = 0.0, m1 = 0.0, a2 = 0.0, m2 = 0.0;
        for (int t = 0; t < 63; t++) {
            double d = s[t + 1] - s[t];
            double ad = fabs(d);
            a1 += ad; if (ad > m1) m1 = ad;
            if (t < 62) {
                double dd = s[t + 2] - 2.0 * s[t + 1] + s[t];
                double add = fabs(dd);
                a2 += add; if (add > m2) m2 = add;
            }
        }
        a1 /= 63.0; a2 /= 62.0;
        double mags[NFREQ], lo = 0.0, hi = 0.0;
        for (int kk = 1; kk <= NFREQ; kk++) {
            double re = 0.0, im = 0.0;
            for (int t = 0; t < 64; t++) {
                double ang = -2.0 * M_PI * (double)kk * (double)t / 64.0;
                re += (s[t] - mean) * cos(ang);
                im += (s[t] - mean) * sin(ang);
            }
            double mag = sqrt(re * re + im * im);
            mags[kk - 1] = mag;
            if (kk <= NFREQ / 2) lo += mag; else hi += mag;
        }
        f[0] = mean; f[1] = sdv; f[2] = mx - mn;
        f[3] = a1; f[4] = m1; f[5] = a2; f[6] = m2;
        for (int kk = 0; kk < NFREQ; kk++) f[7 + kk] = mags[kk];
        f[7 + NFREQ] = hi / (lo + 1e-9);
        double z = b;
        for (int j = 0; j < F && j < 7 + NFREQ + 1; j++)
            z += w[j] * ((f[j] - mu[j]) / sd[j]);
        unsigned char out = (z > 0.0) ? 1 : 0;
        unsigned char rec[1] = {out};
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(rec, 1, 1, stdout);
    }
    return 0;
}
```