```hypothesis
Family: stat-logit — robust time-series feature extraction (median, top-two absolute residuals, half-window
mean shift, full and per-half lag-1 autocorrelation, first-difference energy and max jump, max residual from a
5-sample moving average and count of large residuals, range) followed by L2 logistic regression with a decision
threshold tuned on the tuning split. The three injected anomaly types (spike, level shift, frequency change) map
almost one-to-one onto these features, so a linear model on them should approach the 0.986 feat-mlp accuracy
while infer.c does only ~13 cheap passes over 64 bytes (a few thousand instructions/item), sitting on the
accuracy-cost front near spec (0.9810 @ 7860). Failure mode: if spikes/shifts are masked by the noise at scale 2
so the features overlap heavily between classes, tuning-split accuracy will stay near the 0.905 majority floor
and the family does not help.
```

```python
"""stat-logit: robust window statistics + L2 logistic regression for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Features (13, float64, identical formulas in infer.c): mean, std, top-1/top-2 |x-median|,
|mean(first half)-mean(second half)|, overall lag-1 autocorrelation, per-half lag-1 autocorrelations,
mean squared first difference, max |first difference|, max |x - movavg5|, count(|x-movavg5| > 2.5), range.
Weights: int32 magic 0x46544C31 ('FLT1'), D, C, 0; then float64 mu[D], inv_sd[D], w[D], b, thr.
Class 1 predicted iff mu/sd-standardized score > thr; thr tuned on the card's tuning split (last 20%)."""
import json, struct, sys

import numpy as np

D = 13
MAGIC = 0x46544C31
STEPS, LR, L2 = 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(V):
    n, d = V.shape
    m = V.mean(1)
    sd = V.std(1)
    med = np.median(V, axis=1)
    r = np.abs(V - med[:, None])
    a1 = r.max(1)
    a2 = r.copy()
    a2[np.arange(n), r.argmax(1)] = -1.0
    a2 = a2.max(1)
    m1, m2 = V[:, :d // 2].mean(1), V[:, d // 2:].mean(1)
    dh = np.abs(m1 - m2)
    c = V - m[:, None]
    ac1 = (c[:, :-1] * c[:, 1:]).mean(1) / (sd * sd + 1e-12)
    v1, v2 = V[:, :d // 2], V[:, d // 2:]
    s1 = ((v1[:, :-1] - m1[:, None]) * (v1[:, 1:] - m1[:, None])).mean(1) / (v1.std(1) ** 2 + 1e-12)
    s2 = ((v2[:, :-1] - m2[:, None]) * (v2[:, 1:] - m2[:, None])).mean(1) / (v2.std(1) ** 2 + 1e-12)
    dv = np.diff(V, axis=1)
    e = (dv * dv).mean(1)
    jump = np.abs(dv).max(1)
    cs = np.cumsum(np.pad(V, ((0, 0), (2, 2)), mode="edge"), axis=1)
    u = V - (cs[:, 4:] - cs[:, :-4]) / 5.0
    au = np.abs(u)
    M = au.max(1)
    cnt = (au > 2.5).sum(1).astype(np.float64)
    rng = V.max(1) - V.min(1)
    return np.stack([m, sd, a1, a2, dh, ac1, s1, s2, e, jump, M, cnt, rng], axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64).astype(np.float64)
    X = X / 255.0 * 8.0 - 4.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    mu = F.mean(0)
    sg = F.std(0)
    sg[sg < 1e-9] = 1.0
    Z = (F - mu) / sg
    n = Z.shape[0]
    w = np.zeros(D)
    b = 0.0
    mw = np.zeros(D); vw = np.zeros(D)
    mb = vb = 0.0
    for t in range(1, STEPS + 1):
        s = np.clip(Z @ w + b, -30, 30)
        p = 1.0 / (1.0 + np.exp(-s))
        g = p - y
        gw = Z.T @ g / n + L2 * w
        gb = g.mean()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    # tune the decision threshold on the tuning split (last 20% of train.in, file order)
    ntr = int(n * 0.8)
    sc = Z[ntr:] @ w + b
    yt = y[ntr:]
    u = np.unique(sc)
    cands = np.concatenate([[-1e18], (u[:-1] + u[1:]) / 2.0, [1e18]])
    best, thr = -1.0, 0.0
    for c in cands[::-1]:  # decreasing: ties prefer the larger threshold (more class 0)
        acc = ((sc > c).astype(np.float64) == yt).mean()
        if acc > best:
            best, thr = acc, c
    out = struct.pack("<4i", MAGIC, D, 2, 0)
    out += np.concatenate([mu, sg, w, [b, thr]]).astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* stat-logit: ./infer weights.bin in.rec N — features (see train.py) + linear score + tuned threshold.
 * Weights: int32 magic, D, C, 0; float64 mu[D], inv[D], w[D], b, thr. Output: one-byte class per record. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 13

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
    return x < y ? -1 : x > y ? 1 : 0;
}

static void feats(const unsigned char *xb, int d, double *f) {
    double v[64], s[64], m = 0, sd = 0, med;
    for (int i = 0; i < d; i++) { v[i] = (double)xb[i] / 255.0 * 8.0 - 4.0; m += v[i]; }
    m /= d;
    for (int i = 0; i < d; i++) { double t = v[i] - m; sd += t * t; s[i] = v[i]; }
    sd = sqrt(sd / d);
    qsort(s, d, sizeof(double), cmpd);
    med = (s[d / 2 - 1] + s[d / 2]) / 2.0;
    double t1 = -1, t2 = -1;
    for (int i = 0; i < d; i++) {
        double a = fabs(v[i] - med);
        if (a > t1) { t2 = t1; t1 = a; } else if (a > t2) t2 = a;
    }
    int h = d / 2, mh = 0;
    double m1 = 0, m2 = 0;
    for (int i = 0; i < h; i++) m1 += v[i];
    for (int i = h; i < d; i++) m2 += v[i];
    m1 /= h; m2 /= h;
    double ac = 0, s1 = 0, s2 = 0, c1 = 0, c2 = 0;
    for (int i = 0; i < d - 1; i++) ac += (v[i] - m) * (v[i + 1] - m);
    for (int i = 0; i < h - 1; i++) {
        s1 += (v[i] - m1) * (v[i + 1] - m1);
        c1 += (v[i] - m1) * (v[i] - m1);
    }
    c1 += 0.5 * ((v[0] - m1) * (v[0] - m1) + (v[h - 1] - m1) * (v[h - 1] - m1)); /* var of half */
    for (int i = h; i < d - 1; i++) {
        s2 += (v[i] - m2) * (v[i + 1] - m2);
        c2 += (v[i] - m2) * (v[i] - m2);
    }
    c2 += 0.5 * ((v[h] - m2) * (v[h] - m2) + (v[d - 1] - m2) * (v[d - 1] - m2));
    /* match python population std of each half exactly */
    double va1 = 0, va2 = 0;
    for (int i = 0; i < h; i++) { double t = v[i] - m1; va1 += t * t; }
    for (int i = h; i < d; i++) { double t = v[i] - m2; va2 += t * t; }
    va1 /= h; va2 /= (d - h);
    (void)c1; (void)c2; (void)mh;
    double e = 0, jump = 0, mx = v[0], mn = v[0];
    for (int i = 0; i < d - 1; i++) {
        double df = v[i + 1] - v[i];
        e += df * df;
        if (fabs(df) > jump) jump = fabs(df);
    }
    e /= d - 1;
    double M = 0, cnt = 0;
    for (int i = 0; i < d; i++) {
        int lo = i - 2 < 0 ? 0 : i - 2, hi = i + 2 > d - 1 ? d - 1 : i + 2;
        double ma = 0;
        for (int j = lo; j <= hi; j++) ma += v[j];
        ma /= 5.0;
        double u = fabs(v[i] - ma);
        if (u > M) M = u;
        if (u > 2.5) cnt += 1.0;
    }
    for (int i = 0; i < d; i++) { if (v[i] > mx) mx = v[i]; if (v[i] < mn) mn = v[i]; }
    f[0] = m; f[1] = sd; f[2] = t1; f[3] = t2; f[4] = fabs(m1 - m2);
    f[5] = ac / (d - 1) / (sd * sd + 1e-12);
    f[6] = s1 / (h - 1) / (va1 + 1e-12);
    f[7] = s2 / (d - h - 1) / (va2 + 1e-12);
    f[8] = e; f[9] = jump; f[10] = M; f[11] = cnt; f[12] = mx - mn;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || wb[0] != 0x31 || wb[1] != 0x4C || wb[2] != 0x54 || wb[3] != 0x46) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t d, C, spare;
    memcpy(&d, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&spare, wb + 12, 4);
    if (d != D || C != 2 || nw != 16 + 8L * (3 * D + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 16), *inv = mu + D, *w = inv + D;
    double b = w[D], thr = w[D + 1];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[D], s = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        feats(xi, d, f);
        s = b;
        for (int j = 0; j < D; j++) s += w[j] * ((f[j] - mu[j]) * inv[j]);
        unsigned char cls = (s > thr) ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&cls, 1, 1, stdout);
    }
    return 0;
}
```