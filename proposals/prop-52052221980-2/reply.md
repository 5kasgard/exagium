```hypothesis
Family: label-sigdet — a physics/shape-feature detector with a small logistic head. Dequantize each 64-byte window to floats, fit the best sinusoid+DC from a fixed frequency grid by least squares, then extract residual features: max |resid|/RMS, log RMS, residual lag-1 autocorrelation, second-half minus first-half mean (level shift), max |first difference| and diff std (spike), best-frequency index and unexplained-variance fraction (frequency change). A weighted logistic regression on these ~8 standardized features is trained with deterministic Adam; the decision threshold is tuned only on the tuning split (last 20% of train.in), then the model is refit on all of train.
Why: the three injected anomaly types (±8 sd spike, +6 sd level shift, frequency change) each map directly onto a dedicated feature, so a linear separator on these features should separate far better than a per-byte linear table, which must rediscover waveform structure from raw byte values.
Cost: ~16 freq × 64 samples of libm-free (precomputed table) arithmetic per item, so cheaper per item than an MLP and comparable to label-linear.
Falsification: if dev accuracy does not exceed label-linear (or match it at clearly lower ns/item), the features do not capture the injected anomalies and the family fails.
```

```python
"""label-sigdet: signal-shape features + logistic head for 64-sample anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, stdlib+numpy, single thread)
Features per window (dequantized v = b*8/255 - 4): fit best of NF sinusoids (f=1..NF cycles/window) + DC by
least squares; residual r: f1=max|r|/rms, f2=log(rms), f3=lag1 autocorr, f4=mean(v[32:])-mean(v[:32]),
f5=max|diff(v)|, f6=std(diff(v)), f7=best freq index, f8=best unexplained variance fraction.
Balanced weighted logistic (Adam, zeros init). Threshold tuned on last 20% of train only, then refit on all.
Weights: int32 magic 0x53474431, d, NF; float32 mean[NF], sd[NF], w[NF], bias, thr. Predict 1 iff score > thr."""
import json, struct, sys

import numpy as np

NF, ITERS, LR, L2 = 16, 1500, 0.2, 1e-3


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = v.shape
    t = np.arange(d)
    ang = 2.0 * np.pi * np.arange(1, NF + 1)[:, None] * t[None, :] / d
    S, Cc = np.sin(ang), np.cos(ang)
    a = v @ S.T
    b = v @ Cc.T
    c0 = v.sum(1)
    sse = (v * v).sum(1)[:, None] - (a * a + b * b) * (2.0 / d) - (c0 * c0) / d
    best = sse.argmin(1)
    idx = np.arange(n)
    r = v - (a[idx, best][:, None] * S[best] + b[idx, best][:, None] * Cc[best] + (c0 / d)[:, None])
    rms = np.sqrt((r * r).mean(1)) + 1e-9
    dv = np.diff(v, axis=1)
    return np.stack([
        np.abs(r).max(1) / rms,
        np.log(rms),
        (r[:, 1:] * r[:, :-1]).sum(1) / ((r * r).sum(1) + 1e-9),
        v[:, d // 2:].mean(1) - v[:, :d // 2].mean(1),
        np.abs(dv).max(1),
        dv.std(1),
        best / float(NF - 1),
        sse[idx, best] / ((v * v).sum(1) + 1e-9),
    ], axis=1)


def fit(F, y):
    mu = F.mean(0)
    sd = F.std(0) + 1e-9
    Z = (F - mu) / sd
    n = len(y)
    n1 = float(y.sum())
    n0 = float(n - n1)
    sw = np.where(y == 1, n / (2.0 * max(n1, 1.0)), n / (2.0 * max(n0, 1.0)))
    sws = sw.sum()
    w = np.zeros(Z.shape[1])
    b0 = 0.0
    m = np.zeros_like(w)
    vv = np.zeros_like(w)
    mb = vb = 0.0
    for it in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b0)))
        g = sw * (p - y)
        gw = Z.T @ g / sws + L2 * w
        gb = g.sum() / sws
        m = 0.9 * m + 0.1 * gw
        vv = 0.999 * vv + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** it)) / (np.sqrt(vv / (1 - 0.999 ** it)) + 1e-8)
        b0 -= LR * (mb / (1 - 0.9 ** it)) / (np.sqrt(vb / (1 - 0.999 ** it)) + 1e-8)
    return mu, sd, w, b0


def score(F, mu, sd, w, b0):
    return ((F - mu) / sd) @ w + b0


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    ntr = n - n // 5  # tuning split = last 20%, file order
    mu, sd, w, b0 = fit(feats(X[:ntr]), y[:ntr])
    st = score(feats(X[ntr:]), mu, sd, w, b0)
    cand = np.linspace(st.min() - 1.0, st.max() + 1.0, 4001)
    acc = ((st[None, :] > cand[:, None]).astype(np.int64) == y[ntr:][None, :]).mean(1)
    thr = cand[int(acc.argmax())]
    mu, sd, w, b0 = fit(feats(X), y)  # refit on all of train
    out = struct.pack("<3i", 0x53474431, 64, NF)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes() + w.astype("<f4").tobytes()
    out += struct.pack("<2f", b0, thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigdet: ./infer weights.bin in.rec N
 * Recomputes the same shape features as train.py (double precision) and thresholds a linear score.
 * Weights: int32 magic 0x53474431, d, NF; float32 mean[NF], sd[NF], w[NF], bias, thr. Output byte: 1 iff score > thr. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x31 || wb[1] != 0x44 || wb[2] != 0x47 || wb[3] != 0x53) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t d, nf;
    memcpy(&d, wb + 4, 4); memcpy(&nf, wb + 8, 4);
    if (d < 4 || nf < 1 || nw != 12L + 4L * (3L * nf) + 8) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mean = (const float *)(wb + 12), *sd = mean + nf, *w = sd + nf;
    float bias, thr;
    memcpy(&bias, w + nf, 4); memcpy(&thr, w + nf + 1, 4);
    double *S = malloc(sizeof(double) * (size_t)nf * d), *C = malloc(sizeof(double) * (size_t)nf * d);
    double *v = malloc(sizeof(double) * d), *r = malloc(sizeof(double) * d), *sse = malloc(sizeof(double) * nf);
    double *a = malloc(sizeof(double) * nf), *b = malloc(sizeof(double) * nf);
    for (int f = 0; f < nf; f++)
        for (int t = 0; t < d; t++) {
            double ang = 2.0 * M_PI * (f + 1) * t / d;
            S[(long)f * d + t] = sin(ang);
            C[(long)f * d + t] = cos(ang);
        }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double sumv2 = 0.0, c0 = 0.0;
        for (int t = 0; t < d; t++) {
            v[t] = xi[t] * (8.0 / 255.0) - 4.0;
            sumv2 += v[t] * v[t]; c0 += v[t];
        }
        int best = 0;
        for (int f = 0; f < nf; f++) {
            a[f] = b[f] = 0.0;
            for (int t = 0; t < d; t++) {
                a[f] += v[t] * S[(long)f * d + t];
                b[f] += v[t] * C[(long)f * d + t];
            }
            sse[f] = sumv2 - (a[f] * a[f] + b[f] * b[f]) * 2.0 / d - c0 * c0 / d;
            if (sse[f] < sse[best]) best = f;
        }
        double ssr = 0.0, maxr = 0.0, lag1 = 0.0;
        for (int t = 0; t < d; t++) {
            r[t] = v[t] - (a[best] * S[(long)best * d + t] + b[best] * C[(long)best * d + t] + c0 / d);
            ssr += r[t] * r[t];
            if (fabs(r[t]) > maxr) maxr = fabs(r[t]);
            if (t) lag1 += r[t] * r[t - 1];
        }
        double rms = sqrt(ssr / d) + 1e-9;
        double m1 = 0.0, m2 = 0.0;
        for (int t = 0; t < d / 2; t++) { m1 += v[t]; m2 += v[d / 2 + t]; }
        m1 /= d / 2; m2 /= d / 2;
        double maxdv = 0.0, dsum = 0.0, dsum2 = 0.0;
        for (int t = 1; t < d; t++) {
            double dv = v[t] - v[t - 1];
            if (fabs(dv) > maxdv) maxdv = fabs(dv);
            dsum += dv; dsum2 += dv * dv;
        }
        double dmean = dsum / (d - 1);
        double dstd = sqrt(dsum2 / (d - 1) - dmean * dmean);
        double f[8] = { maxr / rms, log(rms), lag1 / (ssr + 1e-9), m2 - m1,
                        maxdv, dstd, best / (double)(nf - 1), sse[best] / (sumv2 + 1e-9) };
        double s = bias;
        for (int j = 0; j < nf; j++) s += w[j] * ((f[j] - mean[j]) / sd[j]);
        out = s > (double)thr ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```