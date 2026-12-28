```hypothesis
Family: label-resid — a robust residual-feature model for fixed-length temporal byte windows. Training first
estimates a per-position robust baseline (median/MAD, iteratively trimmed using only windows whose key is 0),
then reduces each window to 7 hand-built anomaly scores: peak |z| residual, tail count, mean |z|, first/second
half level-shift z, and peak/mean |z| of second differences (which detect frequency changes that leave pointwise
residuals small), plus global mean residual. A ridge-regularised logistic regression (deterministic IRLS, no
seeds needed) maps the 7 features to the label. The card says anomalies are a +-(8 sd) spike, +6 sd level shift
or a frequency change on smooth sinusoids, so per-position and second-difference residuals should separate
classes almost linearly — far better than a per-byte additive table, which cannot express temporal contrast.
Failure signature: if dev accuracy of label-resid is <= label-linear, the injected anomalies are not captured
by per-position/second-difference contrasts and the family should be dropped. Inference is O(d) per item,
cheaper than any learned hidden layer.
```

```python
"""label-resid: robust per-position residual features + logistic head for fixed-length temporal byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, stdlib+numpy, single thread)
Weights file: magic "RSD1", int32 d, nfeat, C; float32 mu[d], sd[d], mu2[d-2], sd2[d-2], fmean[nfeat],
fstd[nfeat], w[nfeat], b."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x31535352  # "RSD1"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def robust_stats(V):
    """Per-position median and scaled MAD, one trim pass at 4 robust sds."""
    mu = np.median(V, axis=0)
    sd = 1.4826 * np.median(np.abs(V - mu), axis=0)
    sd = np.maximum(sd, 0.05)
    keep = np.abs(V - mu) <= 4.0 * sd
    cnt = keep.sum(0)
    mu2 = np.where(cnt > 0, (V * keep).sum(0) / np.maximum(cnt, 1), mu)
    var = np.where(cnt > 1, ((V - mu2) ** 2 * keep).sum(0) / np.maximum(cnt - 1, 1), sd ** 2)
    sd2 = np.maximum(np.sqrt(var), 0.05)
    return mu2, sd2


def features(V, mu, sd, mu2, sd2):
    n, d = V.shape
    r = (V - mu) / sd
    f1 = np.abs(r).max(1)
    f2 = (np.abs(r) > 2.5).sum(1) / d
    f3 = np.abs(r).mean(1)
    sdm = sd.mean()
    dm = (V[:, d // 2:].mean(1) - mu[d // 2:].mean()) - (V[:, : d // 2].mean(1) - mu[: d // 2].mean())
    f4 = np.abs(dm) / (sdm * math.sqrt(2.0 / (d // 2)))
    D2 = V[:, 2:] - 2.0 * V[:, 1:-1] + V[:, :-2]
    r2 = (D2 - mu2) / sd2
    f5 = np.abs(r2).max(1)
    f6 = np.abs(r2).mean(1)
    f7 = r.mean(1)
    return np.stack([f1, f2, f3, f4, f5, f6, f7], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = X.shape[0]
    norm = X[y == 0] if (y == 0).sum() >= 10 else X
    mu, sd = robust_stats(norm)
    D2n = norm[:, 2:] - 2.0 * norm[:, 1:-1] + norm[:, :-2]
    mu2, sd2 = robust_stats(D2n)
    F = features(X, mu, sd, mu2, sd2)
    fmean, fstd = F.mean(0), F.std(0)
    fstd = np.where(fstd > 1e-9, fstd, 1.0)
    Z = (F - fmean) / fstd
    Zc = np.concatenate([Z, np.ones((n, 1))], axis=1)
    w = np.zeros(Zc.shape[1])
    lam = 1e-3
    for _ in range(40):  # ridge IRLS, deterministic
        p = 1.0 / (1.0 + np.exp(-(Zc @ w)))
        p = np.clip(p, 1e-9, 1 - 1e-9)
        g = Zc.T @ (p - y) + lam * np.concatenate([w[:-1], np.zeros(1)])
        Wd = p * (1 - p)
        Hs = (Zc * Wd[:, None]).T @ Zc + lam * np.diag(np.concatenate([np.ones(Z.shape[1]), np.zeros(1)]))
        try:
            step = np.linalg.solve(Hs + 1e-9 * np.eye(Hs.shape[0]), g)
        except np.linalg.LinAlgError:
            break
        wnew = w - step
        if np.max(np.abs(wnew - w)) < 1e-10:
            w = wnew
            break
        w = wnew
    out = struct.pack("<4s3i", b"RSD1", d, Z.shape[1], int(card["classes"]))
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += mu2.astype("<f4").tobytes() + sd2.astype("<f4").tobytes()
    out += fmean.astype("<f4").tobytes() + fstd.astype("<f4").tobytes()
    out += w[:-1].astype("<f4").tobytes() + np.array([w[-1]], "<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N
 * Reads weights from train.py ("RSD1"), recomputes the 7 residual features per 64-byte window in double,
 * applies the logistic head, writes one byte per record (1 = anomalous). */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "RSD1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, nf, C;
    memcpy(&d, wb + 4, 4); memcpy(&nf, wb + 8, 4); memcpy(&C, wb + 12, 4);
    long nmu2 = (long)d - 2;
    long expect = 16 + 4L * (2L * d + 2L * nmu2 + 2L * nf + nf + 1);
    if (d < 4 || d > 65536 || nf != 7 || C != 2 || nw != expect) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sd = mu + d;
    const float *mu2 = sd + d, *sd2 = mu2 + nmu2;
    const float *fmean = sd2 + nmu2, *fstd = fmean + nf;
    const float *w = fstd + nf, *b = w + nf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        const unsigned char *v = x + pos + 4; pos += 4 + k;
        double dd = d, half = d / 2;
        double f[7];
        double a1 = 0, a2 = 0, a3 = 0, s1 = 0, s2 = 0, m1 = 0, m2 = 0;
        double vmax = -1e30, vmin = 1e30;
        for (int j = 0; j < d; j++) {
            double r = ((double)v[j] - mu[j]) / sd[j];
            double ar = fabs(r);
            if (ar > a1) a1 = ar;
            if (ar > 2.5) a2 += 1.0;
            a3 += ar;
            s1 += r;
            if (j < half) { m1 += (double)v[j] - mu[j]; } else { m2 += (double)v[j] - mu[j]; }
            if (v[j] > vmax) vmax = v[j];
            if (v[j] < vmin) vmin = v[j];
        }
        double sdm = 0;
        for (int j = 0; j < d; j++) sdm += sd[j];
        sdm /= dd;
        double dm = (m2 / half - 0.0) - (m1 / half - 0.0);
        double f4 = fabs(dm) / (sdm * sqrt(2.0 / half));
        double b5 = 0, b6 = 0;
        for (int j = 0; j + 2 < d; j++) {
            double d2 = (double)v[j] - 2.0 * v[j + 1] + v[j + 2];
            double r2 = (d2 - mu2[j]) / sd2[j];
            double a = fabs(r2);
            if (a > b5) b5 = a;
            b6 += a;
        }
        f[0] = a1; f[1] = a2 / dd; f[2] = a3 / dd; f[3] = f4;
        f[4] = b5; f[5] = b6 / (dd - 2.0); f[6] = s1 / dd;
        double z = *b;
        for (int t = 0; t < nf; t++)
            z += (double)w[t] * ((f[t] - (double)fmean[t]) / (double)fstd[t]);
        unsigned char out = (z >= 0.0) ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```