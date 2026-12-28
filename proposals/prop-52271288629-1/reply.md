```hypothesis
Family: label-featlog — hand-engineered time-series anomaly features (window mean/std, max |1st/2nd difference| for spikes, deviation from a 5-point running median, per-quarter means and stds for level shifts, zero-crossing counts and lag-1 autocorrelation per half for frequency changes) standardized and fed to a multinomial logistic regression trained by full-batch Adam in numpy, exported as a small float32 weight file; infer.c recomputes the same 18 features in double and does one dot product per class.
Why: the anomalies are large, structured, and local (±8 sd spikes, +6 sd level shifts, mid-window frequency changes), so a few interpretable statistics separate them far better than 64 independent byte weights (label-linear's table), which must learn temporal structure implicitly. Cost per item drops to ~18 short loops instead of 64×C table lookups.
Falsifier: if dev accuracy of label-featlog is ≤ label-linear (or the reproduce gate fails), the engineered features miss the injected anomaly modes and the family should be dropped.
```

```python
"""Feature-engineered logistic regression for byte-window anomaly labels.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
18 double-precision features per 64-byte window: mean, std, max |d1|, max |d2|,
max/mean |x - median5|, 4 segment means, 4 segment stds, zero crossings per half,
lag-1 autocorrelation per half. Standardized, full-batch Adam, softmax CE.
Weights: int32 magic 0x46455431, D, C; float32 mu[D], sd[D], W[D][C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x46455431
LR, EPOCHS, L2 = 0.1, 2000, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, L = v.shape
    m = v.mean(1)
    sd = v.std(1)
    d1 = np.abs(np.diff(v, axis=1)).max(1)
    d2 = np.abs(np.diff(v, 2, axis=1)).max(1)
    pad = np.concatenate([np.repeat(v[:, :1], 2, 1), v, np.repeat(v[:, -1:], 2, 1)], axis=1)
    win = np.lib.stride_tricks.sliding_window_view(pad, 5, axis=1)
    med = np.median(win, axis=-1)
    r = v - med
    spike = np.abs(r).max(1)
    mabs = np.abs(r).mean(1)
    seg = v.reshape(n, 4, L // 4)
    sm = seg.mean(2)
    ss = seg.std(2)
    c = v - m[:, None]
    zc1 = (np.abs(np.diff(np.sign(c[:, :L // 2]), axis=1)) > 0).sum(1).astype(np.float64)
    zc2 = (np.abs(np.diff(np.sign(c[:, L // 2:]), axis=1)) > 0).sum(1).astype(np.float64)

    def ac1(h):
        h = h - h.mean(1, keepdims=True)
        return (h[:, :-1] * h[:, 1:]).sum(1) / ((h * h).sum(1) + 1e-12)

    a1, a2 = ac1(v[:, :L // 2]), ac1(v[:, L // 2:])
    return np.column_stack([m, sd, d1, d2, spike, mabs,
                            sm[:, 0], sm[:, 1], sm[:, 2], sm[:, 3],
                            ss[:, 0], ss[:, 1], ss[:, 2], ss[:, 3],
                            zc1, zc2, a1, a2])


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    F = features(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    n, D = Z.shape
    W = np.zeros((D, C))
    b = np.zeros(C)
    Y = np.eye(C)[y]
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, EPOCHS + 1):
        s = Z @ W + b
        s -= s.max(1, keepdims=True)
        P = np.exp(s)
        P /= P.sum(1, keepdims=True)
        g = (P - Y) / n
        gW = Z.T @ g + L2 * W
        gb = g.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, D, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlog: ./infer weights.bin in.rec N — recompute the 18 anomaly features in
 * double, then argmax of a linear model. Format: int32 magic 0x46455431, D, C;
 * float32 mu[D], sd[D], W[D][C], b[C]. Output records: 1 byte, the class. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 18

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

static int dcmp(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double median5(const double *v, int j, int L) {
    double w[5];
    for (int i = -2; i <= 2; i++) {
        int q = j + i; if (q < 0) q = 0; if (q >= L) q = L - 1;
        w[i + 2] = v[q];
    }
    qsort(w, 5, sizeof(double), dcmp);
    return w[2];
}

static void feat(const unsigned char *xb, int L, double *f) {
    double v[256];
    for (int j = 0; j < L; j++) v[j] = xb[j] * (8.0 / 255.0) - 4.0;
    double m = 0; for (int j = 0; j < L; j++) m += v[j]; m /= L;
    double sd = 0; for (int j = 0; j < L; j++) { double e = v[j] - m; sd += e * e; }
    sd = sqrt(sd / L);
    double d1 = 0, d2 = 0;
    for (int j = 0; j + 1 < L; j++) { double a = fabs(v[j + 1] - v[j]); if (a > d1) d1 = a; }
    for (int j = 0; j + 2 < L; j++) { double a = fabs(v[j + 2] - 2 * v[j + 1] + v[j]); if (a > d2) d2 = a; }
    double sp = 0, ma = 0;
    for (int j = 0; j < L; j++) {
        double e = fabs(v[j] - median5(v, j, L));
        if (e > sp) sp = e; ma += e;
    }
    ma /= L;
    int q = L / 4, h = L / 2;
    for (int s = 0; s < 4; s++) {
        double sm = 0; for (int j = s * q; j < (s + 1) * q; j++) sm += v[j];
        sm /= q;
        double ss = 0; for (int j = s * q; j < (s + 1) * q; j++) { double e = v[j] - sm; ss += e * e; }
        ss = sqrt(ss / q);
        f[6 + s] = sm; f[10 + s] = ss;
    }
    int zc[2] = {0, 0};
    for (int half = 0; half < 2; half++) {
        double prev = v[half * h] - m;
        for (int j = half * h + 1; j < half * h + h; j++) {
            double cur = v[j] - m;
            double a = prev > 0 ? 1 : prev < 0 ? -1 : 0;
            double b = cur > 0 ? 1 : cur < 0 ? -1 : 0;
            if (a != b) zc[half]++;
            prev = cur;
        }
    }
    double a1 = 0, a2 = 0;
    for (int half = 0; half < 2; half++) {
        double hm = 0; for (int j = half * h; j < half * h + h; j++) hm += v[j];
        hm /= h;
        double num = 0, den = 0;
        for (int j = half * h; j < half * h + h; j++) { double e = v[j] - hm; den += e * e; }
        for (int j = half * h; j + 1 < half * h + h; j++)
            num += (v[j] - hm) * (v[j + 1] - hm);
        double a = num / (den + 1e-12);
        if (half == 0) a1 = a; else a2 = a;
    }
    f[0] = m; f[1] = sd; f[2] = d1; f[3] = d2; f[4] = sp; f[5] = ma;
    f[14] = (double)zc[0]; f[15] = (double)zc[1]; f[16] = a1; f[17] = a2;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, Din, C;
    memcpy(&magic, wb, 4); memcpy(&Din, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (magic != 0x46455431 || Din != D || C < 1 || C > 256 ||
        nw != 12L + 4L * (2L * D + (long)D * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *sd = mu + D;
    const float *W = sd + D, *b = W + (long)D * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[D], z[D], s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes\n", i, k); return 3; }
        feat(xi, 64, f);
        for (int j = 0; j < D; j++) z[j] = (f[j] - (double)mu[j]) / (double)sd[j];
        for (int c = 0; c < C; c++) {
            double t = (double)b[c];
            for (int j = 0; j < D; j++) t += z[j] * (double)W[(long)j * C + c];
            s[c] = t;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```