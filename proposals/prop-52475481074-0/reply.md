```hypothesis
Family: "featlog-anomaly" — a hand-crafted feature + logistic-regression classifier. The three injected anomaly types
(spike, level shift, frequency change) are each visible in cheap engineered statistics that a raw-byte linear model
must learn from scratch: max |first/second difference| and max |y - median-filter residual| catch spikes, the
mean-half difference and max 4-sample block-mean step catch level shifts, and DFT magnitude peak ratio / band
energies / half-split spectrum catch frequency changes. 23 standardized features + class-balanced logistic regression,
with the decision threshold tuned on the tuning split (last 20% of train.in) and weights refit on all of train.
Prediction: byte 1 iff score > stored threshold. Should beat label-linear (which sees only z-scored raw bytes and is
calibrated to the majority class) by a clear margin on dev accuracy. Falsification: if dev accuracy <= label-linear's,
the engineered features do not separate the anomaly types better than raw-byte regression.
```

```python
"""Feature-engineered logistic regression for the anomaly card (fixed 64-byte windows).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread, full batch)
23 features per window: mean/std/max |y|; diff stats (max/mean/std |d1|, max |d2|); median-filter residuals
(medfilt3, medfilt5); half-split mean gap and half stds; max consecutive 4-sample block-mean step; DFT magnitude
peak index, peak/sum ratio, 8 band energies. Standardized, class-balanced logistic regression (Adam, L2).
Threshold tuned on the tuning split (last 20% of train.in, file order), then refit on all of train.
Weights file: int32 magic 0x414E4631 ('ANF1'), int32 F; float32 thr, mean[F], invsd[F], w[F], b."""
import json, struct, sys

import numpy as np

F = 23
LR, L2, EPOCHS = 0.05, 1e-3, 600


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def medfilt(y, k):
    r = k // 2
    pad = np.pad(y, ((0, 0), (r, r)), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, 2 * r + 1)
    return np.median(win, axis=2)


def features(X):
    y = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = y.shape[0]
    d1 = np.diff(y, axis=1)
    d2 = np.diff(d1, axis=1)
    m3 = medfilt(y, 3)
    m5 = medfilt(y, 5)
    bm = y.reshape(n, 16, 4).mean(axis=2)
    sp = np.abs(np.fft.rfft(y, axis=1))[:, 1:33]
    bands = sp.reshape(n, 8, 4).sum(axis=2)
    pk = sp.max(axis=1)
    pki = sp.argmax(axis=1)
    f = np.empty((n, F))
    f[:, 0] = y.mean(1)
    f[:, 1] = y.std(1)
    f[:, 2] = np.abs(y).max(1)
    f[:, 3] = np.abs(d1).max(1)
    f[:, 4] = np.abs(d1).mean(1)
    f[:, 5] = d1.std(1)
    f[:, 6] = np.abs(d2).max(1)
    f[:, 7] = np.abs(y - m3).max(1)
    f[:, 8] = np.abs(y - m5).max(1)
    f[:, 9] = np.abs(y[:, 32:].mean(1) - y[:, :32].mean(1))
    f[:, 10] = y[:, :32].std(1)
    f[:, 11] = y[:, 32:].std(1)
    f[:, 12] = np.abs(np.diff(bm, axis=1)).max(1)
    f[:, 13] = pki.astype(np.float64)
    f[:, 14] = pk / (sp.sum(1) + 1e-9)
    f[:, 15:23] = bands
    return f


def fit(Xf, y):
    mu = Xf.mean(0)
    sd = Xf.std(0)
    sd[sd < 1e-12] = 1.0
    Z = (Xf - mu) / sd
    n = len(y)
    npos = max(int(y.sum()), 1)
    nneg = max(n - int(y.sum()), 1)
    sw = np.where(y == 1, n / (2.0 * npos), n / (2.0 * nneg))
    w = np.zeros(F)
    b = 0.0
    mw = np.zeros(F); vw = np.zeros(F)
    mb = vb = 0.0
    for t in range(1, EPOCHS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = (p - y) * sw
        gw = Z.T @ g / n + L2 * w
        gb = g.mean()
        mw = 0.9 * mw + 0.1 * gw
        vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        c1 = 1 - 0.9 ** t
        c2 = 1 - 0.999 ** t
        w -= LR * (mw / c1) / (np.sqrt(vw / c2) + 1e-8)
        b -= LR * (mb / c1) / (np.sqrt(vb / c2) + 1e-8)
    return w, b, mu, sd


def pick_threshold(s, y):
    order = np.argsort(-s)
    ss, yy = s[order], y[order]
    m = len(y)
    npos = yy.sum()
    nneg = m - npos
    tp = np.cumsum(yy)
    fp = np.cumsum(1 - yy)
    accs = np.concatenate([[nneg], tp + (nneg - fp)]).astype(np.float64)
    best = int(np.argmax(accs))  # predicting the top `best` items as positive; ties -> smaller prefix
    if best == 0:
        return float(ss[0] + 1.0)
    if best == m:
        return float(ss[-1] - 1.0)
    return float((ss[best - 1] + ss[best]) / 2.0)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    cut = n - n // 5  # tuning split: last 20% of train.in, file order
    w, b, mu, sd = fit(features(X[:cut]), y[:cut])
    sv = (features(X[cut:]) - mu) / sd @ w + b
    thr = pick_threshold(sv, y[cut:])
    w, b, mu, sd = fit(features(X), y)
    out = struct.pack("<2i", 0x414E4631, F)
    out += np.array([thr] + list(mu) + list(sd) + list(w) + [b], dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* featlog-anomaly: ./infer weights.bin in.rec N
 * 23 engineered features per 64-byte window, standardized, scored by a stored linear model with a stored
 * threshold; output byte = 1 iff score > threshold. Weights format (see train.py):
 * int32 magic 0x414E4631, int32 F; float32 thr, mean[F], invsd[F], w[F], b. Size = 16 + 12*F bytes. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define D 64
#define F 23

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

static double med_n(double *v, int n) { /* insertion sort; n <= 5 */
    for (int i = 1; i < n; i++) { double x = v[i]; int j = i - 1;
        while (j >= 0 && v[j] > x) { v[j + 1] = v[j]; j--; }
        v[j + 1] = x; }
    return v[n / 2];
}

static void features(const unsigned char *b, double *f) {
    double y[D], d1[D - 1], d2[D - 2], m3[D], m5[D], bm[16], re, im, sp[33];
    for (int i = 0; i < D; i++) y[i] = b[i] / 255.0 * 8.0 - 4.0;
    for (int i = 0; i < D - 1; i++) d1[i] = y[i + 1] - y[i];
    for (int i = 0; i < D - 2; i++) d2[i] = d1[i + 1] - d1[i];
    for (int i = 0; i < D; i++) {
        double w3[3], w5[5]; int c3 = 0, c5 = 0;
        for (int j = i - 2; j <= i + 2; j++) {
            int jj = j < 0 ? 0 : (j >= D ? D - 1 : j);
            w5[c5++] = y[jj];
            if (j >= i - 1) w3[c3++] = y[jj];
        }
        m3[i] = med_n(w3, 3); m5[i] = med_n(w5, 5);
    }
    for (int i = 0; i < 16; i++) {
        bm[i] = (y[4 * i] + y[4 * i + 1] + y[4 * i + 2] + y[4 * i + 3]) / 4.0;
    }
    for (int k = 1; k <= 32; k++) {
        re = im = 0.0;
        for (int j = 0; j < D; j++) {
            double a = -2.0 * M_PI * (double)j * (double)k / (double)D;
            re += y[j] * cos(a); im += y[j] * sin(a);
        }
        sp[k] = sqrt(re * re + im * im);
    }
    double s = 0.0; int pki = 1; double pk = sp[1];
    for (int k = 1; k <= 32; k++) {
        s += sp[k];
        if (sp[k] > pk) { pk = sp[k]; pki = k; }
    }
    f[0] = 0.0; for (int i = 0; i < D; i++) f[0] += y[i]; f[0] /= D;
    f[1] = 0.0; for (int i = 0; i < D; i++) { double t = y[i] - f[0]; f[1] += t * t; }
    f[1] = sqrt(f[1] / D);
    f[2] = fabs(y[0]); for (int i = 1; i < D; i++) if (fabs(y[i]) > f[2]) f[2] = fabs(y[i]);
    f[3] = fabs(d1[0]); for (int i = 1; i < D - 1; i++) if (fabs(d1[i]) > f[3]) f[3] = fabs(d1[i]);
    f[4] = 0.0; for (int i = 0; i < D - 1; i++) f[4] += fabs(d1[i]); f[4] /= D - 1;
    f[5] = 0.0; for (int i = 0; i < D - 1; i++) { double t = d1[i] - f[4]; f[5] += t * t; }
    f[5] = sqrt(f[5] / (D - 1));
    f[6] = fabs(d2[0]); for (int i = 1; i < D - 2; i++) if (fabs(d2[i]) > f[6]) f[6] = fabs(d2[i]);
    f[7] = fabs(y[0] - m3[0]); for (int i = 1; i < D; i++) { double t = fabs(y[i] - m3[i]); if (t > f[7]) f[7] = t; }
    f[8] = fabs(y[0] - m5[0]); for (int i = 1; i < D; i++) { double t = fabs(y[i] - m5[i]); if (t > f[8]) f[8] = t; }
    double mh = 0.0, mt = 0.0;
    for (int i = 0; i < 32; i++) { mh += y[i]; mt += y[i + 32]; }
    mh /= 32.0; mt /= 32.0;
    f[9] = fabs(mt - mh);
    f[10] = 0.0; for (int i = 0; i < 32; i++) { double t = y[i] - mh; f[10] += t * t; }
    f[10] = sqrt(f[10] / 32.0);
    f[11] = 0.0; for (int i = 0; i < 32; i++) { double t = y[i + 32] - mt; f[11] += t * t; }
    f[11] = sqrt(f[11] / 32.0);
    f[12] = fabs(bm[1] - bm[0]);
    for (int i = 1; i < 15; i++) if (fabs(bm[i + 1] - bm[i]) > f[12]) f[12] = fabs(bm[i + 1] - bm[i]);
    f[13] = (double)(pki - 1);
    f[14] = pk / (s + 1e-9);
    for (int bnd = 0; bnd < 8; bnd++) {
        double e = 0.0;
        for (int k = 1; k <= 4; k++) e += sp[bnd * 4 + k];
        f[15 + bnd] = e;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic; int32_t f;
    memcpy(&magic, wb, 4); memcpy(&f, wb + 4, 4);
    if (magic != 0x414E4631 || f != F || nw != 16 + 12L * F) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *fl = (const float *)(wb + 8);
    const double thr = fl[0];
    const float *mu = fl + 1, *invsd = fl + 1 + F, *w = fl + 1 + 2 * F;
    const double bias = fl[1 + 3 * F];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double fv[F], sc;
    unsigned char out = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, fv);
        sc = bias;
        for (int j = 0; j < F; j++) sc += w[j] * ((fv[j] - (double)mu[j]) * (double)invsd[j]);
        out = sc > thr ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    free(wb); free(x);
    return 0;
}
```