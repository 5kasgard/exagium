```hypothesis
Family: label-feat-logit — feature-based logistic regression for anomaly windows.
Instead of per-byte lookup tables (label-linear), I compute 32 interpretable window statistics
(mean, spread, lag-1/lag-2 difference stats, linear-trend residual stats, first-half vs
second-half asymmetries, lag-1 autocorrelation overall and per half, and Goertzel amplitudes
at k=1..8 cycles/window plus peak stats), then fit L2 logistic regression and tune the decision
threshold on the tuning split (last 20% of train.in).
Why it should win: all three injected anomaly types (spike, level shift, frequency change) are
defined by local/temporal structure that per-byte tables can only reach through brute-force
interactions; these features expose them directly (max|2nd difference| for spikes, half-mean
gap for shifts, half-autocorrelation gap and spectral-peak features for frequency changes),
so a 32-parameter linear head should generalize better from 4000 windows than a 64x2 table.
Features are quantized to 1e-4 so the C and Python paths agree bit-for-bit.
Failure mode: if anomalies are already linearly separable in raw byte space, label-linear ties
or wins; if dev accuracy <= label-linear's, the hypothesis is refuted.
Cost: ~a few thousand double ops per item, no tables — far below label-linear's 64x2 lookups
plus 64-length dot products.
```

```python
"""Feature-based logistic regression for 64-byte anomaly windows (label-feat-logit).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
32 window features (spread, difference, trend-residual, half-asymmetry, autocorrelation,
Goertzel amplitude at k=1..8), quantized to 1e-4; standardized; L2 logistic regression via
full-batch Adam; decision threshold tuned for accuracy on the tuning split (last 20% of
train.in, file order), then the model is trained on all rows.
weights.bin: int32 magic 0x46544C31, int32 K, 0, 0; then float64 logit_tau, mu[K], sd[K],
w[K], b. infer.c recomputes the features and thresholds the score at logit_tau."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x46544C31
D = 64


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def r10k(f):
    return float(np.rint(f * 10000.0)) / 10000.0


def feats(xb):
    n = D
    s = [xb[i] * 8.0 / 255.0 - 4.0 for i in range(n)]
    mean = 0.0
    for i in range(n):
        mean += s[i]
    mean /= n
    acc = 0.0
    for i in range(n):
        acc += (s[i] - mean) * (s[i] - mean)
    std = math.sqrt(acc / n)
    mn = s[0]
    mx = s[0]
    for i in range(1, n):
        if s[i] < mn:
            mn = s[i]
        if s[i] > mx:
            mx = s[i]
    rng = mx - mn
    d1 = [s[i + 1] - s[i] for i in range(n - 1)]
    mad1 = 0.0
    maxd1 = 0.0
    sq1 = 0.0
    for i in range(n - 1):
        a = abs(d1[i])
        mad1 += a
        sq1 += d1[i] * d1[i]
        if a > maxd1:
            maxd1 = a
    mad1 /= n - 1
    sd1 = math.sqrt(sq1 / (n - 1))
    d2 = [s[i + 2] - 2.0 * s[i + 1] + s[i] for i in range(n - 2)]
    mad2 = 0.0
    maxd2 = 0.0
    for i in range(n - 2):
        a = abs(d2[i])
        mad2 += a
        if a > maxd2:
            maxd2 = a
    mad2 /= n - 2
    tm = (n - 1) / 2.0
    tt = 0.0
    for i in range(n):
        u = i - tm
        tt += u * u
    st = 0.0
    for i in range(n):
        st += (i - tm) * (s[i] - mean)
    slope = st / tt
    r = [s[i] - mean - slope * (i - tm) for i in range(n)]
    ss = 0.0
    maxr = 0.0
    mar = 0.0
    for i in range(n):
        ss += r[i] * r[i]
        a = abs(r[i])
        mar += a
        if a > maxr:
            maxr = a
    rstd = math.sqrt(ss / n)
    mar /= n
    ac1 = 0.0
    for i in range(n - 1):
        ac1 += r[i] * r[i + 1]
    ac1 = ac1 / ss if ss > 0.0 else 0.0
    h = n // 2
    m1 = 0.0
    for i in range(h):
        m1 += s[i]
    m1 /= h
    m2 = 0.0
    for i in range(h, n):
        m2 += s[i]
    m2 /= h
    q1 = 0.0
    for i in range(h):
        q1 += (s[i] - m1) * (s[i] - m1)
    sdh1 = math.sqrt(q1 / h)
    q2 = 0.0
    for i in range(h, n):
        q2 += (s[i] - m2) * (s[i] - m2)
    sdh2 = math.sqrt(q2 / (n - h))
    mad1a = 0.0
    for i in range(h - 1):
        mad1a += abs(d1[i])
    mad1a /= h - 1
    mad1b = 0.0
    for i in range(h - 1, n - 1):
        mad1b += abs(d1[i])
    mad1b /= n - h
    amps = []
    for k in range(1, 9):
        c = 0.0
        sn = 0.0
        for i in range(n):
            c += s[i] * math.cos(2.0 * math.pi * k * i / n)
            sn += s[i] * math.sin(2.0 * math.pi * k * i / n)
        amps.append(2.0 * math.hypot(c, sn) / n)
    peak = amps[0]
    pk = 0.0
    for k in range(1, 8):
        if amps[k] > peak:
            peak = amps[k]
            pk = float(k)
    srt = sorted(amps)
    peak2 = srt[-2]
    ratio = peak2 / peak if peak > 1e-12 else 0.0
    r1 = r[:h]
    r2 = r[h:]
    ss1 = 0.0
    for i in range(h):
        ss1 += r1[i] * r1[i]
    ss2 = 0.0
    for i in range(h, n):
        ss2 += r2[i - h] * r2[i - h]
    ac1h1 = 0.0
    for i in range(h - 1):
        ac1h1 += r1[i] * r1[i + 1]
    ac1h1 = ac1h1 / ss1 if ss1 > 0.0 else 0.0
    ac1h2 = 0.0
    for i in range(h - 1):
        ac1h2 += r2[i] * r2[i + 1]
    ac1h2 = ac1h2 / ss2 if ss2 > 0.0 else 0.0
    F = [mean, std, mn, mx, rng, mad1, maxd1, sd1, mad2, maxd2, slope,
         rstd, maxr, mar, ac1, abs(m1 - m2), abs(sdh1 - sdh2), abs(mad1a - mad1b)]
    F += amps + [peak, pk, ratio, ac1h1, ac1h2, abs(ac1h1 - ac1h2)]
    return [r10k(f) for f in F]


def main():
    card = json.load(open(sys.argv[1]))
    if card["input"]["bytes"] != D:
        sys.exit("this family expects 64-byte items")
    X = records(sys.argv[2])
    y = [r[0] for r in records(sys.argv[3])]
    n = len(X)
    F = np.array([feats(r) for r in X], dtype=np.float64)
    K = F.shape[1]
    mu = F.mean(0)
    sd = F.std(0)
    sd = np.where(sd == 0.0, 1.0, sd)
    Z = (F - mu) / sd
    yv = np.asarray(y, dtype=np.float64)
    w = np.zeros(K)
    b = 0.0
    m = np.zeros(K)
    v = np.zeros(K)
    mb = vb = 0.0
    lr, l2, T = 0.05, 1e-3, 3000
    for t in range(1, T + 1):
        z = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))
        g = p - yv
        gw = Z.T @ g / n + l2 * w
        gb = g.mean()
        m = 0.9 * m + 0.1 * gw
        v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        w -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= lr * (mb / (1 - 0.9 ** t)) / (math.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w + b, -60.0, 60.0)))
    ni = n - n // 5  # tuning split: last 20% of train.in, file order
    yt = np.asarray(y[ni:], dtype=bool)
    pt = p[ni:]
    best = None
    for i in range(1, 20):
        tau = i / 20.0
        acc = float(((pt >= tau) == yt).mean())
        if best is None or acc > best[0] + 1e-12 or \
           (abs(acc - best[0]) <= 1e-12 and abs(tau - 0.5) < abs(best[1] - 0.5)):
            best = (acc, tau)
    logit = math.log(best[1] / (1.0 - best[1]))
    out = struct.pack("<4i", MAGIC, K, 0, 0) + struct.pack("<d", logit)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += w.astype("<f8").tobytes() + struct.pack("<d", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-feat-logit inference: ./infer weights.bin in.rec N
 * Recomputes the 32 window features (identical double-precision code path as train.py,
 * quantized to 1e-4), standardizes, thresholds score >= logit_tau. Output: one byte per
 * record, the class index, framed with a 4-byte little-endian length. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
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

static double r10k(double f) { return rint(f * 10000.0) / 10000.0; }

#define NF 32

static void feats(const unsigned char *xb, double *F) {
    int n = D;
    double s[D];
    for (int i = 0; i < n; i++) s[i] = xb[i] * 8.0 / 255.0 - 4.0;
    double mean = 0.0;
    for (int i = 0; i < n; i++) mean += s[i];
    mean /= n;
    double acc = 0.0;
    for (int i = 0; i < n; i++) acc += (s[i] - mean) * (s[i] - mean);
    double std = sqrt(acc / n);
    double mn = s[0], mx = s[0];
    for (int i = 1; i < n; i++) {
        if (s[i] < mn) mn = s[i];
        if (s[i] > mx) mx = s[i];
    }
    double rng = mx - mn;
    double d1[D - 1];
    for (int i = 0; i < n - 1; i++) d1[i] = s[i + 1] - s[i];
    double mad1 = 0.0, maxd1 = 0.0, sq1 = 0.0;
    for (int i = 0; i < n - 1; i++) {
        double a = fabs(d1[i]);
        mad1 += a; sq1 += d1[i] * d1[i];
        if (a > maxd1) maxd1 = a;
    }
    mad1 /= n - 1;
    double sd1 = sqrt(sq1 / (n - 1));
    double mad2 = 0.0, maxd2 = 0.0;
    for (int i = 0; i < n - 2; i++) {
        double v = s[i + 2] - 2.0 * s[i + 1] + s[i];
        double a = fabs(v);
        mad2 += a;
        if (a > maxd2) maxd2 = a;
    }
    mad2 /= n - 2;
    double tm = (n - 1) / 2.0, tt = 0.0;
    for (int i = 0; i < n; i++) { double u = i - tm; tt += u * u; }
    double st = 0.0;
    for (int i = 0; i < n; i++) st += (i - tm) * (s[i] - mean);
    double slope = st / tt;
    double r[D], ss = 0.0, maxr = 0.0, mar = 0.0;
    for (int i = 0; i < n; i++) {
        r[i] = s[i] - mean - slope * (i - tm);
        ss += r[i] * r[i];
        double a = fabs(r[i]);
        mar += a;
        if (a > maxr) maxr = a;
    }
    double rstd = sqrt(ss / n);
    mar /= n;
    double ac1 = 0.0;
    for (int i = 0; i < n - 1; i++) ac1 += r[i] * r[i + 1];
    ac1 = ss > 0.0 ? ac1 / ss : 0.0;
    int h = n / 2;
    double m1 = 0.0;
    for (int i = 0; i < h; i++) m1 += s[i];
    m1 /= h;
    double m2 = 0.0;
    for (int i = h; i < n; i++) m2 += s[i];
    m2 /= h;
    double q1 = 0.0;
    for (int i = 0; i < h; i++) q1 += (s[i] - m1) * (s[i] - m1);
    double sdh1 = sqrt(q1 / h);
    double q2 = 0.0;
    for (int i = h; i < n; i++) q2 += (s[i] - m2) * (s[i] - m2);
    double sdh2 = sqrt(q2 / (n - h));
    double mad1a = 0.0;
    for (int i = 0; i < h - 1; i++) mad1a += fabs(d1[i]);
    mad1a /= h - 1;
    double mad1b = 0.0;
    for (int i = h - 1; i < n - 1; i++) mad1b += fabs(d1[i]);
    mad1b /= n - h;
    double amps[8];
    for (int k = 1; k <= 8; k++) {
        double c = 0.0, sn = 0.0;
        for (int i = 0; i < n; i++) {
            c += s[i] * cos(2.0 * M_PI * k * i / n);
            sn += s[i] * sin(2.0 * M_PI * k * i / n);
        }
        amps[k - 1] = 2.0 * hypot(c, sn) / n;
    }
    double peak = amps[0], pk = 0.0;
    for (int k = 1; k < 8; k++)
        if (amps[k] > peak) { peak = amps[k]; pk = (double)k; }
    double srt[8];
    memcpy(srt, amps, sizeof srt);
    for (int i = 0; i < 8; i++)
        for (int j = i + 1; j < 8; j++)
            if (srt[j] < srt[i]) { double t = srt[i]; srt[i] = srt[j]; srt[j] = t; }
    double peak2 = srt[6];
    double ratio = peak > 1e-12 ? peak2 / peak : 0.0;
    double ss1 = 0.0;
    for (int i = 0; i < h; i++) ss1 += r[i] * r[i];
    double ss2 = 0.0;
    for (int i = h; i < n; i++) ss2 += r[i] * r[i];
    double ac1h1 = 0.0;
    for (int i = 0; i < h - 1; i++) ac1h1 += r[i] * r[i + 1];
    ac1h1 = ss1 > 0.0 ? ac1h1 / ss1 : 0.0;
    double ac1h2 = 0.0;
    for (int i = h; i < n - 1; i++) ac1h2 += r[i] * r[i + 1];
    ac1h2 = ss2 > 0.0 ? ac1h2 / ss2 : 0.0;
    int o = 0;
    F[o++] = mean; F[o++] = std; F[o++] = mn; F[o++] = mx; F[o++] = rng;
    F[o++] = mad1; F[o++] = maxd1; F[o++] = sd1; F[o++] = mad2; F[o++] = maxd2;
    F[o++] = slope; F[o++] = rstd; F[o++] = maxr; F[o++] = mar; F[o++] = ac1;
    F[o++] = fabs(m1 - m2); F[o++] = fabs(sdh1 - sdh2); F[o++] = fabs(mad1a - mad1b);
    for (int k = 0; k < 8; k++) F[o++] = amps[k];
    F[o++] = peak; F[o++] = pk; F[o++] = ratio;
    F[o++] = ac1h1; F[o++] = ac1h2; F[o++] = fabs(ac1h1 - ac1h2);
    for (int i = 0; i < NF; i++) F[i] = r10k(F[i]);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, K;
    memcpy(&magic, wb, 4);
    memcpy(&K, wb + 4, 4);
    if (magic != 0x46544C31 || K < 1 || K > 1024 || K != NF ||
        nw != 16 + 8L * (3L * K + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 16);
    const double *sd = mu + K;
    const double *w = sd + K;
    const double *b = w + K;
    const double tau = *(b + 1);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        feats(xi, F);
        double sc = *b;
        for (int j = 0; j < K; j++) sc += w[j] * (F[j] - mu[j]) / sd[j];
        unsigned char cls = sc >= tau ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```