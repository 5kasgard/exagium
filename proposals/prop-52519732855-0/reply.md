```hypothesis
Family: label-anofeat — handcrafted time-series anomaly features + logistic regression.
The anomalies are physically structured: an injected spike makes one huge |first difference|, a level
shift makes a sustained jump (large |d| and |second difference| plus elevated high-frequency energy
ratio), and a frequency change raises diff energy and breaks lag-1 autocorrelation of the clean
sinusoid. Ten cheap features (max/mean/std of diffs, max second diff, HF energy ratio, max deviation
from a 5-point running median, max |y-mean|, range, lag-1 autocorr, mean) should separate the two
classes far better than a linear model on raw quantized bytes, which must learn the sinusoid shape
itself. Cost per item is ~one linear pass over 10 floats — far below label-linear's 64x256 table
lookups. Failure mode: if a linear readout on these features cannot beat label-linear on dev
accuracy, the anomaly signatures are not captured by pointwise difference statistics and the family
should be dropped.
```
```python
"""label-anofeat: handcrafted anomaly features + logistic regression for 64-sample ordinal windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features are computed on y = v*(8/255)-4 (float32, matching infer.c exactly):
 f0 max|d1|, f1 mean|d1|, f2 std(d1), f3 max|d2|, f4 sum(d1^2)/var(y),
 f5 max|y - runmed5|, f6 max|y-mean|, f7 max-min, f8 lag1 autocorr, f9 mean(y).
Standardized, L2-regularized logistic regression, full-batch Adam.
Weights: int32 magic 0x414E4F46, int32 n, float32 mu[n], sd[n], w[n], bias."""
import json, struct, sys

import numpy as np

NF = 10
MAGIC = 0x414E4F46
LR, L2, STEPS = 0.05, 1e-3, 4000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def runmed5_max_dev(y):
    n = len(y)
    worst = 0.0
    for t in range(n):
        lo, hi = max(0, t - 2), min(n, t + 3)
        w = np.sort(y[lo:hi])
        m = w[len(w) // 2] if len(w) % 2 else 0.5 * (w[len(w) // 2 - 1] + w[len(w) // 2])
        worst = max(worst, abs(float(y[t] - m)))
    return worst


def feats(v):
    v = np.asarray(v, dtype=np.float32)
    y = v * (8.0 / 255.0) - 4.0
    d = np.diff(y)
    dd = np.diff(d)
    mu = y.mean()
    yc = y - mu
    var = float(yc @ yc)
    f = np.empty(NF, dtype=np.float64)
    f[0] = np.abs(d).max()
    f[1] = np.abs(d).mean()
    f[2] = d.std()
    f[3] = np.abs(dd).max()
    f[4] = float(d @ d) / (var + 1e-6)
    f[5] = runmed5_max_dev(y)
    f[6] = np.abs(yc).max()
    f[7] = float(y.max() - y.min())
    f[8] = float(yc[:-1] @ yc[1:]) / (var + 1e-6)
    f[9] = float(mu)
    return f.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = np.stack([feats(X[i]) for i in range(len(X))]).astype(np.float64)
    mu, sd = F.mean(0), F.std(0)
    sd[sd < 1e-8] = 1.0
    Z = (F - mu) / sd
    w = np.zeros(NF)
    b = 0.0
    mw = np.zeros(NF); vw = np.zeros(NF); mb = 0.0; vb = 0.0
    n = len(y)
    for t in range(1, STEPS + 1):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-np.clip(s, -30, 30)))
        g = (p - y) / n
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<2i", MAGIC, NF)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<f", float(b))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes the 10 handcrafted features per 64-byte window (see train.py), standardizes with the
 * stored mu/sd, and outputs class 1 if the logistic score + bias > 0, else 0. One output byte per
 * input record. Weight format: int32 magic 0x414E4F46, int32 n, float32 mu[n], sd[n], w[n], bias. */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static void sort5(float *a, int n) { /* insertion sort, n <= 5 */
    for (int i = 1; i < n; i++) { float v = a[i]; int j = i - 1;
        while (j >= 0 && a[j] > v) { a[j + 1] = a[j]; j--; } a[j + 1] = v; }
}

#define NF 10

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw != 8 + 4L * 3 * NF) { fprintf(stderr, "bad weights size\n"); return 3; }
    int32_t magic, n;
    memcpy(&magic, wb, 4); memcpy(&n, wb + 4, 4);
    if (magic != 0x414E4F46 || n != NF) { fprintf(stderr, "bad weights\n"); return 3; }
    const float *mu = (const float *)(wb + 8);
    const float *sd = mu + NF;
    const float *w  = sd + NF;
    const float *bias = w + NF;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out1;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k < 8) { fprintf(stderr, "item %ld too short\n", i); return 3; }
        int d = (int)k;
        float y[512];
        if (d > 512) { fprintf(stderr, "item too long\n"); return 3; }
        for (int t = 0; t < d; t++) y[t] = (float)xi[t] * (8.0f / 255.0f) - 4.0f;
        int nd = d - 1, ndd = d - 2;
        float maxad = 0, sumad = 0, maxadd = 0;
        for (int t = 0; t < nd; t++) {
            float a = fabsf(y[t + 1] - y[t]);
            if (a > maxad) maxad = a;
            sumad += a;
        }
        for (int t = 0; t < ndd; t++) {
            float a = fabsf((y[t + 2] - y[t + 1]) - (y[t + 1] - y[t]));
            if (a > maxadd) maxadd = a;
        }
        float m = 0;
        for (int t = 0; t < d; t++) m += y[t];
        m /= (float)d;
        float var = 0, sumd2 = 0, sdc = 0, maxdev = 0, mn = y[0], mx = y[0];
        for (int t = 0; t < d; t++) { float c = y[t] - m; var += c * c; }
        for (int t = 0; t < nd; t++) { float c = y[t + 1] - y[t]; sumd2 += c * c; sdc += c * c; }
        sdc = sqrtf(sdc / (float)nd - 0.0f); /* placeholder, corrected below */
        float dmean = 0;
        for (int t = 0; t < nd; t++) dmean += y[t + 1] - y[t];
        dmean /= (float)nd;
        float dv = 0;
        for (int t = 0; t < nd; t++) { float c = (y[t + 1] - y[t]) - dmean; dv += c * c; }
        sdc = sqrtf(dv / (float)nd);
        for (int t = 0; t < d; t++) {
            float c = fabsf(y[t] - m);
            if (c > maxdev) maxdev = c;
            if (y[t] < mn) mn = y[t];
            if (y[t] > mx) mx = y[t];
        }
        float maxmed = 0;
        float win[5];
        for (int t = 0; t < d; t++) {
            int lo = t - 2 < 0 ? 0 : t - 2, hi = t + 3 > d ? d : t + 3, c = 0;
            for (int u = lo; u < hi; u++) win[c++] = y[u];
            sort5(win, c);
            float med = (c & 1) ? win[c / 2] : 0.5f * (win[c / 2 - 1] + win[c / 2]);
            float a = fabsf(y[t] - med);
            if (a > maxmed) maxmed = a;
        }
        float f[NF];
        f[0] = maxad;
        f[1] = sumad / (float)nd;
        f[2] = sdc;
        f[3] = maxadd;
        f[4] = sumd2 / (var + 1e-6f);
        f[5] = maxmed;
        f[6] = maxdev;
        f[7] = mx - mn;
        f[8] = 0;
        for (int t = 0; t < d - 1; t++) f[8] += (y[t] - m) * (y[t + 1] - m);
        f[8] /= (var + 1e-6f);
        f[9] = m;
        float s = *bias;
        for (int j = 0; j < NF; j++) s += w[j] * ((f[j] - mu[j]) / sd[j]);
        out1 = s > 0.0f ? 1 : 0;
        put_rec(stdout, &out1, 1);
    }
    return 0;
}
```