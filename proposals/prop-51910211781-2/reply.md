```hypothesis
Family: label-anofeat — a hand-crafted feature extractor (robust spike score via median/MAD z, max |z|, CUSUM-style max split-mean shift, zero-crossing-count range across four sub-windows, max/std of first differences, skew) fed into a plain logistic regression, with the decision threshold tuned on the card's tuning split (last 20% of train).
Why: the three anomaly types (spike, level shift, frequency change) are each almost linearly separable in one of these statistics, whereas label-linear must learn them from 64 raw-byte table weights with a global bias structure; 7 interpretable features + tuned threshold should beat it on accuracy at ~100x lower per-item cost (O(L) arithmetic, no 64x256 table lookups).
Falsification: if dev accuracy of anofeat <= label-linear's dev accuracy (or fails to clearly beat the 0.905 majority floor), the features do not capture the injected anomalies and the family should be dropped.
```
```python
"""label-anofeat: hand-crafted anomaly features + logistic regression with tuned threshold.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: fixed steps, no rng)
Features (on v = byte*8/255 - 4): robust z max (median/MAD), z max (mean/sd), max split-mean
shift / sd over splits L/8..7L/8, range of sign-change counts over 4 diff sub-windows,
max |first diff| / sd, std of first diffs / sd, skew. Weights file (little-endian):
int32 magic 0x31464E41, F, C, 0; float32 bias, threshold, mu[F], sd[F], w[F]."""
import json, struct, sys

import numpy as np

F = 7
MAGIC = 0x31464E41
STEPS, LR, L2 = 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, L = v.shape
    mu = v.mean(1, keepdims=True)
    sd = v.std(1) + 1e-9
    f = np.empty((n, F))
    med = np.median(v, axis=1)
    mad = np.median(np.abs(v - med[:, None]), axis=1)
    f[:, 0] = np.abs(v - med[:, None]).max(1) / (1.4826 * mad + 1e-6)
    f[:, 1] = np.abs(v - mu).max(1) / sd
    cs = np.cumsum(v, axis=1)
    tot = cs[:, -1]
    best = np.zeros(n)
    for s in range(L // 8, 7 * L // 8 + 1):
        d = np.abs((tot - cs[:, s - 1]) / (L - s) - cs[:, s - 1] / s) / sd
        best = np.maximum(best, d)
    f[:, 2] = best
    dg = v[:, 1:] - v[:, :-1]
    sg = dg > 0
    cross = (sg[:, 1:] != sg[:, :-1]).astype(np.float64)
    ids = (np.arange(L - 1) * 4) // (L - 1)
    cnt = np.stack([cross[:, ids == k].sum(1) for k in range(4)], axis=1)
    f[:, 3] = cnt.max(1) - cnt.min(1)
    f[:, 4] = np.abs(dg).max(1) / sd
    f[:, 5] = dg.std(1) / sd
    m = v - mu
    f[:, 6] = (m ** 3).mean(1) / sd ** 3
    return f


def fit(Z, y, w0=None):
    n = Z.shape[0]
    w = np.zeros(F) if w0 is None else w0.copy()
    b = 0.0
    mw = np.zeros(F); vw = np.zeros(F); mb = 0.0; vb = 0.0
    for t in range(1, STEPS + 1):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) / n
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return w, b


def main():
    card = json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    L = card["input"]["bytes"]
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, L)
    n = X.shape[0]
    Fm = feats(X)
    muF = Fm.mean(0)
    sdF = Fm.std(0)
    sdF[sdF < 1e-12] = 1.0
    Z = (Fm - muF) / sdF
    w, b = fit(Z, y)
    # tune the decision threshold on the tuning split (last 20% of train.in, file order)
    ts = int(n * 0.8)
    st = Z[ts:] @ w + b
    yt = y[ts]
    grid = np.linspace(st.min(), st.max(), 201)
    best_thr, best_acc = 0.0, -1.0
    for thr in grid:
        acc = ((st > thr).astype(np.float64) == yt).mean()
        if acc > best_acc:
            best_acc, best_thr = acc, float(thr)
    out = struct.pack("<4i", MAGIC, F, int(card["classes"]), 0)
    out += struct.pack("<2f", b, best_thr)
    out += muF.astype("<f4").tobytes() + sdF.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes the 7 anomaly features per record (see train.py), standardizes with stored
 * mu/sd, scores with logistic weights, predicts 1 if score > threshold. Weights file:
 * int32 magic 0x31464E41, F, C, 0; float32 bias, threshold, mu[F], sd[F], w[F]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 7
#define MAGIC 0x31464E41

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static void isort(double *a, int n) {
    for (int i = 1; i < n; i++) {
        double v = a[i]; int j = i - 1;
        while (j >= 0 && a[j] > v) { a[j + 1] = a[j]; j--; }
        a[j + 1] = v;
    }
}

static double medianOf(double *a, int n) { /* matches numpy.median on a copy */
    isort(a, n);
    return n % 2 ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf, C, zero;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&zero, wb + 12, 4);
    if (magic != MAGIC || nf != F || C != 2 || nw != 16 + 4 * (2 + 3 * F)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    float bias, thr, mu[F], sd[F], w[F];
    memcpy(&bias, wb + 16, 4); memcpy(&thr, wb + 20, 4);
    memcpy(mu, wb + 24, 4 * F); memcpy(sd, wb + 24 + 4 * F, 4 * F);
    memcpy(w, wb + 24 + 12 * F, 4 * F);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *r = next_rec(x, nx, &pos, &k);
        int L = (int)k;
        if (L < 16) { fprintf(stderr, "item %ld too short\n", i); return 3; }
        double v[256], tmp[256], f[F];
        if (L > 256) { fprintf(stderr, "item %ld too long\n", i); return 3; }
        for (int j = 0; j < L; j++) v[j] = (double)r[j] * (8.0 / 255.0) - 4.0;
        double mu = 0.0;
        for (int j = 0; j < L; j++) mu += v[j];
        mu /= L;
        double var = 0.0;
        for (int j = 0; j < L; j++) var += (v[j] - mu) * (v[j] - mu);
        double sdv = sqrt(var / L) + 1e-9;
        for (int j = 0; j < L; j++) tmp[j] = v[j];
        double med = medianOf(tmp, L);
        for (int j = 0; j < L; j++) tmp[j] = fabs(v[j] - med);
        double mad = medianOf(tmp, L);
        double zr = 0.0, zm = 0.0, sk = 0.0;
        for (int j = 0; j < L; j++) {
            double a = fabs(v[j] - med); if (a > zr) zr = a;
            double b2 = fabs(v[j] - mu); if (b2 > zm) zm = b2;
            double d3 = (v[j] - mu); sk += d3 * d3 * d3;
        }
        f[0] = zr / (1.4826 * mad + 1e-6);
        f[1] = zm / sdv;
        double cs[256], tot = 0.0;
        for (int j = 0; j < L; j++) { tot += v[j]; cs[j] = tot; }
        double best = 0.0;
        for (int s = L / 8; s <= 7 * L / 8; s++) {
            double left = cs[s - 1] / s, right = (tot - cs[s - 1]) / (L - s);
            double d = fabs(right - left) / sdv;
            if (d > best) best = d;
        }
        f[2] = best;
        double dg[256];
        int cnt[4] = {0, 0, 0, 0};
        double dmax = 0.0, dmean = 0.0;
        for (int j = 0; j + 1 < L; j++) {
            dg[j] = v[j + 1] - v[j];
            if (fabs(dg[j]) > dmax) dmax = fabs(dg[j]);
            dmean += dg[j];
        }
        int nd = L - 1;
        dmean /= nd;
        double dvar = 0.0;
        for (int j = 0; j < nd; j++) dvar += (dg[j] - dmean) * (dg[j] - dmean);
        for (int j = 0; j + 1 < nd; j++)
            if ((dg[j] > 0) != (dg[j + 1] > 0)) cnt[(j * 4) / nd < 4 ? (j * 4) / nd : 3]++;
        int cmin = cnt[0], cmax = cnt[0];
        for (int b4 = 1; b4 < 4; b4++) {
            if (cnt[b4] < cmin) cmin = cnt[b4];
            if (cnt[b4] > cmax) cmax = cnt[b4];
        }
        f[3] = (double)(cmax - cmin);
        f[4] = dmax / sdv;
        f[5] = sqrt(dvar / nd) / sdv;
        f[6] = (sk / L) / (sdv * sdv * sdv);
        double s = (double)bias;
        for (int j = 0; j < F; j++) s += (double)w[j] * ((f[j] - (double)mu[j]) / (double)sd[j]);
        unsigned char out = s > (double)thr ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```