```hypothesis
Family: featstat — 26 hand-engineered anomaly statistics per 64-byte window (level and half-window
means/stds, spike stats via 3-point median and second differences, zero-crossing rates and per-half
zero-crossing / lag-1 autocorrelation asymmetry for frequency change, a level-shift scan over all
cut points, high-pass energy ratio, trend-removal residuals, MAD, skew, kurtosis) fed to a small
ReLU MLP (H=12) trained with Adam.
Why: the card says anomalies are exactly spike, level shift, or frequency change; the three feature
groups target each mechanism directly, so a tiny model on informative features should beat raw-byte
linear (0.9595) while infer.c recomputes ~26 cheap scans in C, costing fewer instructions per item
than the 2394 of label-linear.
Failure signal: if dev accuracy stays at or below label-linear (~0.96), the statistics miss the
injected anomalies (e.g. frequency change not visible in zero-crossing/autocorrelation asymmetry)
and the family should be dropped.
```

```python
"""featstat: hand-engineered anomaly statistics + small ReLU MLP for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
26 robust statistics per window (targets: spike, level shift, frequency change). Weights file:
int32 magic 0x46535431, NF, H, C; float32 mu[NF], isd[NF], W1[NF][H], b1[H], W2[H][C], b2[C].
infer.c recomputes the identical features in double precision."""
import json, math, struct, sys

import numpy as np

D, NF, H = 64, 26, 12
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 150


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(y):
    n = len(y)
    f = []
    m = sum(y) / n
    var = sum((v - m) ** 2 for v in y) / n
    sd = math.sqrt(var)
    f += [m, sd, min(y), max(y)]
    a, b = y[:32], y[32:]
    m1 = sum(a) / 32.0
    m2 = sum(b) / 32.0
    s1 = math.sqrt(sum((v - m1) ** 2 for v in a) / 32.0)
    s2 = math.sqrt(sum((v - m2) ** 2 for v in b) / 32.0)
    f += [m1, m2, m2 - m1, s1, s2, abs(s2 - s1)]
    best = 0.0  # spike: distance from 3-point median (clipped edges)
    for t in range(n):
        p = y[t - 1] if t > 0 else y[0]
        q = y[t + 1] if t < n - 1 else y[n - 1]
        med = p + q + y[t] - max(p, q, y[t]) - min(p, q, y[t])
        d = abs(y[t] - med)
        if d > best:
            best = d
    f.append(best)
    best = 0.0  # max |second difference|
    for t in range(2, n):
        d = abs(y[t] - 2 * y[t - 1] + y[t - 2])
        if d > best:
            best = d
    f.append(best)
    zc = 0  # zero crossings about the mean
    for t in range(n - 1):
        if (y[t] - m) * (y[t + 1] - m) < 0:
            zc += 1
    f.append(float(zc))
    eps = 1e-12
    ac1 = sum((y[t] - m) * (y[t + 1] - m) for t in range(n - 1)) / (var * n + eps)
    ac2 = sum((y[t] - m) * (y[t + 2] - m) for t in range(n - 2)) / (var * n + eps)
    f += [ac1, ac2]
    hp = [y[t] - 0.5 * (y[t - 1] + y[t + 1]) for t in range(1, n - 1)]
    hpe = sum(v * v for v in hp) / (n - 2)
    f += [hpe, hpe / (var + eps)]
    t0 = (n - 1) / 2.0
    den = sum((t - t0) ** 2 for t in range(n))
    slope = sum((t - t0) * (y[t] - m) for t in range(n)) / den
    f.append(slope)
    r = [y[t] - m - slope * (t - t0) for t in range(n)]
    rm = sum(r) / n
    rsd = math.sqrt(sum((v - rm) ** 2 for v in r) / n)
    f += [rsd, max(abs(v) for v in r)]
    ad = sorted(abs(v - m) for v in y)
    f.append(1.4826 * (ad[31] + ad[32]) / 2.0)
    if sd > 1e-9:
        z = [(v - m) / sd for v in y]
        f.append(sum(v ** 3 for v in z) / n)
        f.append(sum(v ** 4 for v in z) / n - 3.0)
    else:
        f += [0.0, 0.0]
    zc1 = zc2 = 0  # per-half zero-crossing asymmetry (frequency change)
    for t in range(31):
        if (y[t] - m) * (y[t + 1] - m) < 0:
            zc1 += 1
    for t in range(32, 63):
        if (y[t] - m) * (y[t + 1] - m) < 0:
            zc2 += 1
    f.append(abs(float(zc1 - zc2)))
    aa = sum((a[t] - m1) * (a[t + 1] - m1) for t in range(31)) / 31.0 / (s1 * s1 + eps)
    ab = sum((b[t] - m2) * (b[t + 1] - m2) for t in range(31)) / 31.0 / (s2 * s2 + eps)
    f.append(abs(aa - ab))
    best = 0.0  # level shift: max over cut points of |mean left - mean right|
    S = sum(y)
    run = 0.0
    for t in range(1, n):
        run += y[t - 1]
        d = abs(run / t - (S - run) / (n - t))
        if d > best:
            best = d
    f.append(best)
    assert len(f) == NF
    return f


def main():
    card = json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Xf = np.array([features([float(v) for v in r]) for r in recs], dtype=np.float64)
    n = Xf.shape[0]
    mu = Xf.mean(axis=0)
    sd = Xf.std(axis=0)
    isd = np.where(sd > 1e-9, 1.0 / np.where(sd > 1e-9, sd, 1.0), 1.0)
    Z = ((Xf - mu) * isd).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (NF, H)) * math.sqrt(6.0 / NF)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W1 + b1
            h = np.maximum(S, 0)
            Sc = h @ W2 + b2
            Sc = Sc - Sc.max(axis=1, keepdims=True)
            P = np.exp(Sc)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (S > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9
                m_ += 0.1 * gr
                v_ *= 0.999
                v_ += 0.001 * gr * gr
                p -= LR * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x46535431, NF, H, C)
    out += mu.astype("<f4").tobytes() + isd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* featstat: 26 hand-engineered anomaly statistics + small ReLU MLP.
 * ./infer weights.bin in.rec N ; each record must be 64 bytes; output one byte, the argmax class. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define D 64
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double F[MAXF];

static void compute_features(const unsigned char *xb) {
    int n = D;
    double y[D];
    for (int i = 0; i < n; i++) y[i] = (double)xb[i];
    double m = 0;
    for (int i = 0; i < n; i++) m += y[i];
    m /= n;
    double var = 0;
    for (int i = 0; i < n; i++) var += (y[i] - m) * (y[i] - m);
    var /= n;
    double sd = sqrt(var);
    double mn = y[0], mx = y[0];
    for (int i = 1; i < n; i++) { if (y[i] < mn) mn = y[i]; if (y[i] > mx) mx = y[i]; }
    F[0] = m; F[1] = sd; F[2] = mn; F[3] = mx;
    double m1 = 0, m2 = 0;
    for (int i = 0; i < 32; i++) { m1 += y[i]; m2 += y[i + 32]; }
    m1 /= 32.0; m2 /= 32.0;
    double s1 = 0, s2 = 0;
    for (int i = 0; i < 32; i++) { s1 += (y[i] - m1) * (y[i] - m1); s2 += (y[i + 32] - m2) * (y[i + 32] - m2); }
    s1 = sqrt(s1 / 32.0); s2 = sqrt(s2 / 32.0);
    F[4] = m1; F[5] = m2; F[6] = m2 - m1; F[7] = s1; F[8] = s2; F[9] = fabs(s2 - s1);
    double best = 0; /* spike vs 3-point median, clipped edges */
    for (int t = 0; t < n; t++) {
        double p = t > 0 ? y[t - 1] : y[0];
        double q = t < n - 1 ? y[t + 1] : y[n - 1];
        double mx3 = p > q ? p : q; if (y[t] > mx3) mx3 = y[t];
        double mn3 = p < q ? p : q; if (y[t] < mn3) mn3 = y[t];
        double med = p + q + y[t] - mx3 - mn3;
        double d = fabs(y[t] - med);
        if (d > best) best = d;
    }
    F[10] = best;
    best = 0; /* max |second difference| */
    for (int t = 2; t < n; t++) {
        double d = fabs(y[t] - 2 * y[t - 1] + y[t - 2]);
        if (d > best) best = d;
    }
    F[11] = best;
    int zc = 0;
    for (int t = 0; t < n - 1; t++) if ((y[t] - m) * (y[t + 1] - m) < 0) zc++;
    F[12] = (double)zc;
    double eps = 1e-12, ac1 = 0, ac2 = 0;
    for (int t = 0; t < n - 1; t++) ac1 += (y[t] - m) * (y[t + 1] - m);
    for (int t = 0; t < n - 2; t++) ac2 += (y[t] - m) * (y[t + 2] - m);
    F[13] = ac1 / (var * n + eps);
    F[14] = ac2 / (var * n + eps);
    double hpe = 0;
    for (int t = 1; t < n - 1; t++) { double h = y[t] - 0.5 * (y[t - 1] + y[t + 1]); hpe += h * h; }
    hpe /= (n - 2);
    F[15] = hpe;
    F[16] = hpe / (var + eps);
    double t0 = (n - 1) / 2.0, den = 0, slope = 0;
    for (int t = 0; t < n; t++) den += (t - t0) * (t - t0);
    for (int t = 0; t < n; t++) slope += (t - t0) * (y[t] - m);
    slope /= den;
    F[17] = slope;
    double r[D], rm = 0, rsd = 0, rmax = 0;
    for (int t = 0; t < n; t++) { r[t] = y[t] - m - slope * (t - t0); rm += r[t]; }
    rm /= n;
    for (int t = 0; t < n; t++) {
        r[t] -= rm; rsd += r[t] * r[t];
        double a = fabs(r[t]); if (a > rmax) rmax = a;
    }
    F[18] = sqrt(rsd / n);
    F[19] = rmax;
    double ad[D];
    for (int i = 0; i < n; i++) ad[i] = fabs(y[i] - m);
    qsort(ad, n, sizeof(double), cmpd);
    F[20] = 1.4826 * (ad[31] + ad[32]) / 2.0;
    if (sd > 1e-9) {
        double sk = 0, ku = 0;
        for (int i = 0; i < n; i++) { double z = (y[i] - m) / sd; sk += z * z * z; ku += z * z * z * z; }
        F[21] = sk / n;
        F[22] = ku / n - 3.0;
    } else { F[21] = 0.0; F[22] = 0.0; }
    int zc1 = 0, zc2 = 0; /* per-half zero-crossing asymmetry: frequency change */
    for (int t = 0; t < 31; t++) if ((y[t] - m) * (y[t + 1] - m) < 0) zc1++;
    for (int t = 32; t < 63; t++) if ((y[t] - m) * (y[t + 1] - m) < 0) zc2++;
    F[23] = fabs((double)(zc1 - zc2));
    double aa = 0, ab = 0; /* per-half lag-1 autocorrelation asymmetry */
    for (int t = 0; t < 31; t++) aa += (y[t] - m1) * (y[t + 1] - m1);
    for (int t = 32; t < 63; t++) ab += (y[t] - m2) * (y[t + 1] - m2);
    aa /= 31.0; ab /= 31.0;
    F[24] = fabs(aa / (s1 * s1 + eps) - ab / (s2 * s2 + eps));
    double S = 0, run = 0; /* level shift scan */
    best = 0;
    for (int i = 0; i < n; i++) S += y[i];
    for (int t = 1; t < n; t++) {
        run += y[t - 1];
        double d = fabs(run / t - (S - run) / (n - t));
        if (d > best) best = d;
    }
    F[25] = best;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46535431) { fprintf(stderr, "bad weights\n"); return 3; }
    int NF = hd[1], Hh = hd[2], C = hd[3];
    if (NF < 1 || NF > MAXF || Hh < 1 || Hh > 4096 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * NF + (long)NF * Hh + Hh + (long)Hh * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *isd = mu + NF;
    const float *W1 = isd + NF, *b1 = W1 + (long)NF * Hh, *W2 = b1 + Hh, *b2 = W2 + (long)Hh * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *u = malloc(sizeof(double) * Hh);
    float *s = malloc(sizeof(float) * C);
    if (!u || !s) { fprintf(stderr, "oom\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        compute_features(xi);
        for (int h = 0; h < Hh; h++) {
            double a = b1[h];
            for (int j = 0; j < NF; j++)
                a += ((F[j] - (double)mu[j]) * (double)isd[j]) * (double)W1[(long)j * Hh + h];
            u[h] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int h = 0; h < Hh; h++)
            for (int c = 0; c < C; c++)
                s[c] += (float)(u[h] * (double)W2[(long)h * C + c]);
        unsigned char bestc = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[bestc]) bestc = (unsigned char)c;
        put_rec(stdout, &bestc, 1);
    }
    return 0;
}
```