```hypothesis
Family: label-featanom — hand-crafted signal features + logistic head, stored as a compact linear model.
Each 64-byte window is decoded to floats and reduced to 12 interpretable features: mean, std, max residual
from a centered 8-sample moving average (spikes), max/mean |first difference|, mean |second difference|,
lag-1 and lag-2 autocorrelation (frequency changes), late/early half std ratio and edge contrast (level
shifts), tail exceedance fraction, and block-mean deviation. The injected anomalies (spike ±8 sd, +6 sd
level shift, frequency change) move these statistics far more than noise does, so a linear separator on
them should beat the 64*256*2 per-byte linear table of label-linear, which must waste capacity learning
positionwise structure. Tuning: decision threshold chosen on the card's tuning split (last 20% of train.in),
then retrained on all of train. Failure mode: if dev accuracy <= label-linear's, the anomalies are not
captured by these statistics and the family should be dropped.
```

```python
"""label-featanom: hand-crafted anomaly features + logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG needed)
Weights format: int32 magic 0x46454131, d, F, C; float32 cut, mu[F], sd[F], W[F][C], b[C].
infer scores margin = f.Z @ W + b, predicts class 1 iff margin > cut."""
import json, math, struct, sys

import numpy as np

LR, STEPS, L2 = 0.05, 1500, 1e-3
MAGIC = 0x46454131
EPS = 1e-9


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Y):
    """Y: (n,64) float64 decoded samples -> (n,F) feature matrix."""
    n, d = Y.shape
    mu = Y.mean(1, keepdims=True)
    sd = Y.std(1, keepdims=True) + EPS
    # centered moving average, window 8 (i-3..i+4), clipped edges
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(Y, axis=1)], axis=1)
    lo = np.clip(np.arange(d) - 3, 0, d)
    hi = np.clip(np.arange(d) + 5, 0, d)
    m8 = (cs[:, hi] - cs[:, lo]) / (hi - lo)
    f_spike = np.abs(Y - m8).max(1)
    d1 = Y[:, 1:] - Y[:, :-1]
    f_maxd1 = np.abs(d1).max(1)
    f_meand1 = np.abs(d1).mean(1)
    d2 = d1[:, 1:] - d1[:, :-1]
    f_meand2 = np.abs(d2).mean(1)

    def corr(a, b):
        a = a - a.mean(1, keepdims=True)
        b = b - b.mean(1, keepdims=True)
        return (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + EPS)

    f_r1 = corr(Y[:, :-1], Y[:, 1:])
    f_r2 = corr(Y[:, :-2], Y[:, 2:])
    s0 = Y[:, :32].std(1) + EPS
    s1 = Y[:, 32:].std(1)
    f_half = s1 / s0
    f_edge = (Y[:, 56:].mean(1) - Y[:, :8].mean(1)) / sd[:, 0]
    f_hi = (np.abs(Y - mu) > 3.0 * sd).mean(1)
    bl = Y.reshape(n, 8, 8).mean(2)
    f_bl = np.abs(bl - mu).max(1) / sd[:, 0]
    F = [mu[:, 0], sd[:, 0], f_spike, f_maxd1, f_meand1, f_meand2,
         f_r1, f_r2, f_half, f_edge, f_hi, f_bl]
    return np.stack(F, axis=1)


def train_logistic(Z, y, steps=STEPS, lr=LR, l2=L2):
    n, f = Z.shape
    W = np.zeros((f, 2))
    b = np.zeros(2)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    Yoh = np.zeros((n, 2)); Yoh[np.arange(n), y] = 1.0
    for t in range(1, steps + 1):
        s = Z @ W + b
        s -= s.max(1, keepdims=True)
        P = np.exp(s); P /= P.sum(1, keepdims=True)
        G = (P - Yoh) / n
        gW = Z.T @ G + l2 * W
        gb = G.sum(0)
        for p, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            p -= lr * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Y = (X.astype(np.float64) - 127.5) * 8.0 / 255.0

    # tuning split: last 20% by file order; choose the decision threshold there only
    nt = len(y) - len(y) // 5
    Zt = features(Y[:nt])
    mut, sdt = Zt.mean(0), Zt.std(0) + EPS
    Zt = (Zt - mut) / sdt
    W, b = train_logistic(Zt, y[:nt])
    margin = Zt @ W + b
    best_cut, best_acc = 0.0, -1.0
    for cut in np.linspace(-2.0, 2.0, 81):
        acc = ((margin > cut).astype(np.int64) == y[:nt]).mean()
        if acc > best_acc:
            best_acc, best_cut = acc, float(cut)

    # final model on all of train, same hyperparameters
    Z = features(Y)
    mu, sd = Z.mean(0), Z.std(0) + EPS
    Zs = (Z - mu) / sd
    W, b = train_logistic(Zs, y)

    out = struct.pack("<4i", MAGIC, d, Z.shape[1], C)
    out += struct.pack("<f", best_cut)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featanom inference: ./infer weights.bin in.rec N
 * Recomputes the 12 signal features from each 64-byte window (identical math to train.py),
 * z-scores them, and predicts class 1 iff the logistic margin exceeds the stored cut. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 12
#define EPS 1e-9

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

static double mean(const double *v, int a, int b) {
    double s = 0; for (int i = a; i < b; i++) s += v[i];
    return s / (b - a);
}

static double stdv(const double *v, int a, int b, double m) {
    double s = 0; for (int i = a; i < b; i++) s += (v[i] - m) * (v[i] - m);
    return sqrt(s / (b - a));
}

static double corr(const double *v, int n, int lag) {
    int m = n - lag;
    double ma = mean(v, 0, m), mb = mean(v, lag, n), sab = 0, sa = 0, sb = 0;
    for (int i = 0; i < m; i++) {
        double a = v[i] - ma, b = v[i + lag] - mb;
        sab += a * b; sa += a * a; sb += b * b;
    }
    return sab / sqrt(sa * sb + EPS);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, f, C;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&f, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != 0x46454131 || d <= 0 || f != F || C != 2 ||
        nw != 16 + 4L * (1 + 3 * f + (long)f * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    float cut, mu[F], sd[F], W[F][2], b[2];
    memcpy(&cut, wb + 16, 4);
    memcpy(mu, wb + 20, 4L * f);
    memcpy(sd, wb + 20 + 4L * f, 4L * f);
    memcpy(W, wb + 20 + 8L * f, 8L * f);
    memcpy(b, wb + 20 + 8L * f + 8L * f, 8);
    free(wb);
    for (int j = 0; j < f; j++) if (!(sd[j] > 0.0f)) { fprintf(stderr, "bad weights\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double y[64];
        if (d > 64) { fprintf(stderr, "window too long\n"); return 3; }
        for (int j = 0; j < d; j++) y[j] = ((double)xi[j] - 127.5) * 8.0 / 255.0;
        double m = mean(y, 0, d), s = stdv(y, 0, d, m) + EPS;
        /* centered moving average, window 8 */
        double m8[64], cs[65];
        cs[0] = 0;
        for (int j = 0; j < d; j++) cs[j + 1] = cs[j] + y[j];
        double f_spike = 0;
        for (int j = 0; j < d; j++) {
            int a = j - 3 < 0 ? 0 : j - 3, e = j + 5 > d ? d : j + 5;
            m8[j] = (cs[e] - cs[a]) / (e - a);
            double r = fabs(y[j] - m8[j]);
            if (r > f_spike) f_spike = r;
        }
        double d1[63], d2[62];
        int n1 = d - 1, n2 = d - 2;
        for (int j = 0; j < n1; j++) d1[j] = y[j + 1] - y[j];
        for (int j = 0; j < n2; j++) d2[j] = d1[j + 1] - d1[j];
        double f_maxd1 = 0, f_meand1 = 0, f_meand2 = 0;
        for (int j = 0; j < n1; j++) { double a = fabs(d1[j]); if (a > f_maxd1) f_maxd1 = a; f_meand1 += a; }
        f_meand1 /= n1;
        for (int j = 0; j < n2; j++) f_meand2 += fabs(d2[j]);
        f_meand2 /= n2;
        double f_r1 = corr(y, d, 1), f_r2 = corr(y, d, 2);
        double s0 = stdv(y, 0, 32, mean(y, 0, 32)) + EPS;
        double f_half = stdv(y, 32, 64, mean(y, 32, 64)) / s0;
        double f_edge = (mean(y, 56, 64) - mean(y, 0, 8)) / s;
        double f_hi = 0;
        for (int j = 0; j < d; j++) if (fabs(y[j] - m) > 3.0 * s) f_hi += 1.0;
        f_hi /= d;
        double f_bl = 0;
        for (int blk = 0; blk < 8; blk++) {
            double bm = mean(y, blk * 8, blk * 8 + 8);
            if (fabs(bm - m) > f_bl) f_bl = fabs(bm - m);
        }
        f_bl /= s;
        double v[F] = {m, s, f_spike, f_maxd1, f_meand1, f_meand2,
                       f_r1, f_r2, f_half, f_edge, f_hi, f_bl};
        double sc[2] = {b[0], b[1]};
        for (int j = 0; j < f; j++) {
            double z = (v[j] - (double)mu[j]) / (double)sd[j];
            sc[0] += z * (double)W[j][0];
            sc[1] += z * (double)W[j][1];
        }
        unsigned char out = (sc[1] - sc[0] > (double)cut) ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    free(x);
    return 0;
}
```