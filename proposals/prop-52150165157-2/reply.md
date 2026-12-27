```hypothesis
Family: "anomaly-feat" — a hand-crafted feature extractor plus balanced logistic regression.
The anomalies are physically structured (isolated spike, level shift, frequency change on a noisy
sinusoid), so features that measure exactly those three things — max second-difference of the
detrended window (spike), split-half mean difference (level shift), and out-of-band DFT energy /
dominant-frequency residual (frequency change) — should separate classes far better than a linear
model on raw bytes, which must learn the sinusoid baseline implicitly. Training is full-batch
deterministic Adam; the decision threshold is tuned on the last 20% of train.in only, then the
final model is retrained on all of train. Inference costs ~10 DFT bins per 64-byte item, cheap.
Failure mode: if dev accuracy <= label-linear's or near the 0.9 majority floor, the feature view
is not capturing the injected anomaly types and the family should be dropped.
```

```python
"""anomaly-feat: hand-crafted anomaly features + balanced logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, single thread)
Features (on dequantized samples, after linear detrend): max |r - med(r)|, rms(r),
max|d2 r|, rms(d2 r), |mean(r[:32])-mean(r[32:])|, out-of-band DFT energy fraction (k=1..10),
1 - peak power fraction, max/rms residual after removing the dominant sinusoid, max|r|.
Weights: int32 magic 0x31465241, d, nf; float64 mu[nf], sd[nf], W[nf], b, thr."""
import json, struct, sys

import numpy as np

NF = 10
MAGIC = 0x31465241
STEPS, LR, L2 = 500, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(S):
    n, d = S.shape
    t = np.arange(d, dtype=np.float64)
    tc = t - t.mean()
    tss = (tc * tc).sum()
    slope = (S * tc).sum(1) / tss
    r = S - slope[:, None] * tc[None, :] - S.mean(1, keepdims=True)
    rs = np.sort(r, axis=1)
    med = 0.5 * (rs[:, d // 2 - 1] + rs[:, d // 2])
    f0 = np.abs(r - med[:, None]).max(1)
    f1 = np.sqrt((r * r).mean(1))
    d2 = r[:, 2:] - 2.0 * r[:, 1:-1] + r[:, :-2]
    f2 = np.abs(d2).max(1)
    f3 = np.sqrt((d2 * d2).mean(1))
    f4 = np.abs(r[:, : d // 2].mean(1) - r[:, d // 2:].mean(1))
    K = 10
    ang = 2.0 * np.pi * t[:, None] * np.arange(1, K + 1)[None, :] / d
    Re = np.einsum("nt,tk->nk", r, np.cos(ang))
    Im = np.einsum("nt,tk->nk", r, np.sin(ang))
    mag2 = Re * Re + Im * Im
    pk = mag2.argmax(1)
    tot = mag2.sum(1) + 1e-300
    idx = np.arange(n)
    neigh = np.zeros(n)
    for off in (-1, 0, 1):
        j = pk + off
        ok = (j >= 0) & (j < K)
        neigh[ok] += mag2[idx[ok], j[ok]]
    f5 = np.clip((tot - neigh) / tot, 0.0, 1.0)
    f6 = 1.0 - mag2[idx, pk] / tot
    a = 2.0 * Re[idx, pk] / d
    b = 2.0 * Im[idx, pk] / d
    resid = r - (a[:, None] * np.cos(ang[:, :, None].transpose(2, 0, 1)[0])[:, :] if False else
                 (np.cos(ang)[:, :] * 0))
    # remove dominant sinusoid component per row
    cospk = np.cos(ang)[idx, pk]  # (n, d)
    sinpk = np.sin(ang)[idx, pk]
    resid = r - a[:, None] * cospk - b[:, None] * sinpk
    f7 = np.abs(resid).max(1)
    f8 = np.sqrt((resid * resid).mean(1))
    f9 = np.abs(r).max(1)
    return np.stack([f0, f1, f2, f3, f4, f5, f6, f7, f8, f9], axis=1)


def fit(F, y, mu, sd):
    Z = (F - mu) / sd
    n = len(y)
    npos = max(int((y == 1).sum()), 1)
    nneg = max(int((y == 0).sum()), 1)
    wgt = np.where(y == 1, n / (2.0 * npos), n / (2.0 * nneg))
    w = np.zeros(NF)
    b = 0.0
    mw = np.zeros(NF); vw = np.zeros(NF)
    mb = 0.0; vb = 0.0
    for t in range(1, STEPS + 1):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) * wgt / n
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return w, b


def main():
    json.load(open(sys.argv[1]))  # card read for contract completeness
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    S = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    n = len(S)
    m = n - n // 5  # last 20% is the tuning split
    F = features(S)
    # stage 1: model on first 80%, tune threshold on last 20%
    F1, y1 = F[:m], y[:m]
    mu1, sd1 = F1.mean(0), F1.std(0); sd1[sd1 == 0] = 1.0
    w1, b1 = fit(F1, y1, mu1, sd1)
    sc = ((F[m:] - mu1) / sd1) @ w1 + b1
    cand = np.unique(sc)
    best_thr, best_acc = None, -1.0
    for thr in np.concatenate([cand, [cand.max() + 1.0]]):
        acc = ((sc > thr).astype(np.float64) == y[m:]).mean()
        if acc > best_acc:
            best_acc, best_thr = acc, float(thr)
    # stage 2: final model on all train, keep tuned threshold
    mu, sd = F.mean(0), F.std(0); sd[sd == 0] = 1.0
    w, b = fit(F, y, mu, sd)
    out = struct.pack("<3i", MAGIC, 64, NF)
    out += np.concatenate([mu, sd, w, [b, best_thr]]).astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anomaly-feat: ./infer weights.bin in.rec N
 * Recomputes the same 10 features in double, classifies score > thr.
 * Weights: int32 magic 0x31465241, d, nf; float64 mu[nf], sd[nf], W[nf], b, thr. */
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
    uint32_t k = buf[*pos] | buf[*pos+1] << 8 | buf[*pos+2] << 16 | (uint32_t)buf[*pos+3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void features(const unsigned char *xb, int d, double *f) {
    double s[64], r[64], d2[64], rs[64];
    double mean = 0.0;
    for (int t = 0; t < d; t++) { s[t] = xb[t] * 8.0 / 255.0 - 4.0; mean += s[t]; }
    mean /= d;
    double tc = (d - 1) / 2.0, tss = 0.0, stc = 0.0;
    for (int t = 0; t < d; t++) { double c = t - tc; tss += c * c; stc += (s[t] - mean) * c; }
    double slope = stc / tss;
    for (int t = 0; t < d; t++) { r[t] = s[t] - slope * (t - tc) - mean; rs[t] = r[t]; }
    qsort(rs, d, sizeof(double), cmpd);
    double med = 0.5 * (rs[d/2 - 1] + rs[d/2]);
    double mabs = 0.0, msq = 0.0;
    for (int t = 0; t < d; t++) { double a = fabs(r[t] - med); if (a > mabs) mabs = a; msq += r[t]*r[t]; }
    f[0] = mabs; f[1] = sqrt(msq / d);
    double mx = 0.0, sq = 0.0; int nd2 = 0;
    for (int t = 1; t + 1 < d; t++) {
        double v = r[t+1] - 2.0*r[t] + r[t-1];
        if (fabs(v) > mx) mx = fabs(v);
        sq += v * v; nd2++;
    }
    f[2] = mx; f[3] = sqrt(sq / nd2);
    double m1 = 0.0, m2 = 0.0;
    for (int t = 0; t < d/2; t++) m1 += r[t];
    for (int t = d/2; t < d; t++) m2 += r[t];
    f[4] = fabs(m1/(d/2) - m2/(d - d/2));
    int K = 10;
    double Re[10] = {0}, Im[10] = {0}, tot = 0.0;
    for (int k = 0; k < K; k++) {
        for (int t = 0; t < d; t++) {
            double a = 2.0 * M_PI * (k + 1) * t / d;
            Re[k] += r[t] * cos(a); Im[k] += r[t] * sin(a);
        }
        tot += Re[k]*Re[k] + Im[k]*Im[k];
    }
    int pk = 0;
    for (int k = 1; k < K; k++)
        if (Re[k]*Re[k] + Im[k]*Im[k] > Re[pk]*Re[pk] + Im[pk]*Im[pk]) pk = k;
    double neigh = 0.0;
    for (int off = -1; off <= 1; off++) {
        int j = pk + off;
        if (j >= 0 && j < K) neigh += Re[j]*Re[j] + Im[j]*Im[j];
    }
    f[5] = (tot - neigh) / tot; if (f[5] < 0) f[5] = 0; if (f[5] > 1) f[5] = 1;
    double pp = Re[pk]*Re[pk] + Im[pk]*Im[pk];
    f[6] = 1.0 - pp / tot;
    double a = 2.0 * Re[pk] / d, b = 2.0 * Im[pk] / d;
    mx = 0.0; sq = 0.0;
    for (int t = 0; t < d; t++) {
        double ang = 2.0 * M_PI * (pk + 1) * t / d;
        double v = r[t] - a * cos(ang) - b * sin(ang);
        if (fabs(v) > mx) mx = fabs(v);
        sq += v * v;
    }
    f[7] = mx; f[8] = sqrt(sq / d);
    mx = 0.0;
    for (int t = 0; t < d; t++) if (fabs(r[t]) > mx) mx = fabs(r[t]);
    f[9] = mx;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x41 || wb[1] != 0x52 || wb[2] != 0x46 || wb[3] != 0x31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int d, nf;
    memcpy(&d, wb + 4, 4); memcpy(&nf, wb + 8, 4);
    if (nf != 10 || d < 2 || d > 64 || nw != 12 + 8L * (3 * nf + 2)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 12), *sd = mu + nf, *W = sd + nf;
    double bias, thr;
    memcpy(&bias, W + nf, 8); memcpy(&thr, W + nf + 1, 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[10];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, d, f);
        double s = bias;
        for (int j = 0; j < nf; j++) s += W[j] * (f[j] - mu[j]) / sd[j];
        unsigned char out = s > thr ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout); fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```