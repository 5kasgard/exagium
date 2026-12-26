```hypothesis
Family: label-anofeat — a hand-engineered anomaly-feature extractor plus a small MLP, for the fixed-size 64-byte windows.
The injected anomalies (spike ±8 sd, level shift +6 sd, frequency change) each leave a crisp signature in cheap
statistics of the sample sequence: spikes dominate second differences and moving-average residuals; level shifts
show up as differences between segment means; frequency changes show up as segment-wise first-difference variance
changes and shifts of spectral energy between halves. I compute ~20 such features (segment means/stds, second-
difference extremes, lag-1 autocorrelation, Goertzel high-frequency energy ratios over the whole/half windows,
kurtosis, MA5-residual max, outlier counts) in double precision, z-score them with training stats, and train a
weighted (imbalance-aware) 12-unit ReLU MLP with Adam, all deterministic (seed 1). Inference is O(64·31) trig
plus a tiny matmul, so it should be comparable to or cheaper per item than label-linear's 64×256 table lookups.
Expect clearly higher dev accuracy than label-linear, since generic per-byte tables must learn these sequence
statistics from scratch while this family hard-codes them. If dev accuracy is not above label-linear, the feature
set (not the classifier) is misspecified and the family should be dropped; if it merely ties, the cost per item
should still be lower.
```

```python
"""label-anofeat: engineered anomaly features + small weighted MLP for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (double): second/first-difference stats, 4-segment mean/std contrasts, global std, kurtosis,
lag-1 autocorr of d, Goertzel high-frequency energy ratios (full + both halves), max |x - MA5|,
count of second-difference outliers, d-chunk std contrast, mean r, inverse chunk-std ratio.
Weights: int32 magic 0x41464531, F, H, C, D; float64 mu[F], sd[F]; float32 W1[F*H], b1[H], W2[H*C], b2[C]."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"
import json, math, struct, sys

import numpy as np

MAGIC = 0x41464531
H, SEED, LR, L2, BATCH, EPOCHS = 12, 1, 3e-3, 1e-4, 64, 150


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    n = X.shape[0]
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d = np.diff(x, axis=1)
    r = np.diff(d, axis=1)
    ad, ar = np.abs(d), np.abs(r)
    out = [ar.mean(1), r.std(1), r.max(1), -r.min(1), ar.max(1), ad.mean(1), ad.max(1)]
    cm = x.reshape(n, 4, 16).mean(2)
    cs = x.reshape(n, 4, 16).std(2)
    out.append(np.abs(cm[:, :, None] - cm[:, None, :]).max(axis=(1, 2)))
    out.append(cs.max(1) / cs.min(1))
    out.append(x.std(1))
    z = x - x.mean(1, keepdims=True)
    v = (z * z).mean(1)
    out.append((z ** 4).mean(1) / (v * v))
    den = (d[:, :-1] * d[:, :-1]).sum(1)
    out.append((d[:, :-1] * d[:, 1:]).sum(1) / (den + 1e-30))
    t = np.arange(64)
    P = np.zeros((n, 32))
    for k in range(1, 32):
        c = np.cos(2 * np.pi * k * t / 64.0)
        s = np.sin(2 * np.pi * k * t / 64.0)
        P[:, k] = (x @ c) ** 2 + (x @ s) ** 2
    out.append(P[:, 16:].sum(1) / (P[:, 1:].sum(1) + 1e-30))
    t2 = np.arange(32)
    for lo, hi in ((0, 32), (32, 64)):
        Q = np.zeros((n, 16))
        seg = x[:, lo:hi]
        for k in range(1, 16):
            c = np.cos(2 * np.pi * k * t2 / 32.0)
            s = np.sin(2 * np.pi * k * t2 / 32.0)
            Q[:, k] = (seg @ c) ** 2 + (seg @ s) ** 2
        out.append(Q[:, 8:].sum(1) / (Q[:, 1:].sum(1) + 1e-30))
    cum = np.concatenate([np.zeros((n, 1)), np.cumsum(x, axis=1)], axis=1)
    a = np.clip(np.arange(64) - 2, 0, 64)
    b = np.clip(np.arange(64) + 3, 0, 64)
    ma = (cum[:, b] - cum[:, a]) / (b - a)
    out.append(np.abs(x - ma).max(1))
    out.append((ar > 5.0 * ar.mean(1, keepdims=True)).sum(1).astype(np.float64))
    ds = d[:, :60].reshape(n, 4, 15).std(2)
    out.append(ds.max(1) / ds.min(1))
    out.append(r.mean(1))
    out.append(cs.min(1) / cs.max(1))
    return np.stack(out, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    D = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Fm = feats(X)
    F = Fm.shape[1]
    mu = Fm.mean(0)
    sd = Fm.std(0)
    sd[sd == 0] = 1.0
    Z = ((Fm - mu) / sd).astype(np.float32)
    n = len(Z)
    posw = np.float32((n - y.sum()) / max(float(y.sum()), 1.0))
    w = np.where(y == 1, posw, np.float32(1.0)).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / (F + H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s0 in range(0, n, BATCH):
            idx = order[s0:s0 + BATCH]
            z, yy, ww = Z[idx], y[idx], w[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            P *= ww[:, None]
            g = (P / ww.sum()).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                p -= LR * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<5i", MAGIC, F, H, C, D)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes the anomaly features of train.py in double precision, then runs the stored MLP.
 * Format: int32 magic 0x41464531, F, H, C, D; float64 mu[F], sd[F]; float32 W1[F*H], b1[H], W2[H*C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x41464531
#define PI 3.14159265358979323846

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

static void features(const unsigned char *qb, double *f) {
    double x[64], d[63], r[62];
    int i, j, k;
    for (i = 0; i < 64; i++) x[i] = qb[i] * 8.0 / 255.0 - 4.0;
    for (i = 0; i < 63; i++) d[i] = x[i + 1] - x[i];
    for (i = 0; i < 62; i++) r[i] = d[i + 1] - d[i];
    double sar = 0, sr = 0, sr2 = 0, maxr = r[0], minr = r[0], maxar = 0;
    double sad = 0, maxad = 0;
    for (i = 0; i < 62; i++) {
        double a = fabs(r[i]);
        sar += a; sr += r[i]; sr2 += r[i] * r[i];
        if (r[i] > maxr) maxr = r[i];
        if (r[i] < minr) minr = r[i];
        if (a > maxar) maxar = a;
    }
    for (i = 0; i < 63; i++) {
        double a = fabs(d[i]);
        sad += a; if (a > maxad) maxad = a;
    }
    f[0] = sar / 62.0;
    f[1] = sqrt(sr2 / 62.0 - (sr / 62.0) * (sr / 62.0));
    f[2] = maxr; f[3] = -minr; f[4] = maxar;
    f[5] = sad / 63.0; f[6] = maxad;
    double cm[4], cs[4];
    for (k = 0; k < 4; k++) {
        double s = 0, s2 = 0;
        for (i = 0; i < 16; i++) { double v = x[k * 16 + i]; s += v; s2 += v * v; }
        cm[k] = s / 16.0; cs[k] = sqrt(s2 / 16.0 - cm[k] * cm[k]);
    }
    double md = 0, cmax = cs[0], cmin = cs[0];
    for (k = 0; k < 4; k++) {
        for (j = k + 1; j < 4; j++) { double a = fabs(cm[k] - cm[j]); if (a > md) md = a; }
        if (cs[k] > cmax) cmax = cs[k];
        if (cs[k] < cmin) cmin = cs[k];
    }
    f[7] = md; f[8] = cmax / cmin;
    double sx = 0, sx2 = 0;
    for (i = 0; i < 64; i++) { sx += x[i]; sx2 += x[i] * x[i]; }
    double mx = sx / 64.0;
    double vx = sx2 / 64.0 - mx * mx;
    f[9] = sqrt(vx);
    double v4 = 0;
    for (i = 0; i < 64; i++) { double z = x[i] - mx; v4 += z * z * z * z; }
    f[10] = (v4 / 64.0) / (vx * vx);
    double den = 0, num = 0;
    for (i = 0; i < 62; i++) { den += d[i] * d[i]; num += d[i] * d[i + 1]; }
    f[11] = num / (den + 1e-30);
    double Ph = 0, Pt = 0;
    for (k = 1; k < 32; k++) {
        double c = 0, s = 0;
        for (i = 0; i < 64; i++) {
            double ang = 2.0 * PI * k * i / 64.0;
            c += x[i] * cos(ang); s += x[i] * sin(ang);
        }
        double p = c * c + s * s;
        Pt += p; if (k >= 16) Ph += p;
    }
    f[12] = Ph / (Pt + 1e-30);
    for (int half = 0; half < 2; half++) {
        double Qh = 0, Qt = 0;
        for (k = 1; k < 16; k++) {
            double c = 0, s = 0;
            for (i = 0; i < 32; i++) {
                double ang = 2.0 * PI * k * i / 32.0;
                c += x[half * 32 + i] * cos(ang); s += x[half * 32 + i] * sin(ang);
            }
            double p = c * c + s * s;
            Qt += p; if (k >= 8) Qh += p;
        }
        f[13 + half] = Qh / (Qt + 1e-30);
    }
    double mmax = 0, cnt = 0;
    for (i = 0; i < 64; i++) {
        int a = i >= 2 ? i - 2 : 0;
        int b = i + 3 <= 64 ? i + 3 : 64;
        double s = 0;
        for (j = a; j < b; j++) s += x[j];
        double e = fabs(x[i] - s / (double)(b - a));
        if (e > mmax) mmax = e;
    }
    f[15] = mmax;
    for (i = 0; i < 62; i++) if (fabs(r[i]) > 5.0 * (sar / 62.0)) cnt += 1.0;
    f[16] = cnt;
    double ds[4];
    for (k = 0; k < 4; k++) {
        double s = 0, s2 = 0;
        for (i = 0; i < 15; i++) { double v = d[k * 15 + i]; s += v; s2 += v * v; }
        ds[k] = sqrt(s2 / 15.0 - (s / 15.0) * (s / 15.0));
    }
    double dmax = ds[0], dmin = ds[0];
    for (k = 1; k < 4; k++) {
        if (ds[k] > dmax) dmax = ds[k];
        if (ds[k] < dmin) dmin = ds[k];
    }
    f[17] = dmax / dmin;
    f[18] = sr / 62.0;
    f[19] = cmin / cmax;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 || wb[0] != (MAGIC & 255) || wb[1] != (MAGIC >> 8 & 255) ||
        wb[2] != (MAGIC >> 16 & 255) || wb[3] != (MAGIC >> 24 & 255)) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t *hd = (int32_t *)wb;
    int F = hd[1], H = hd[2], C = hd[3], D = hd[4];
    if (F < 1 || F > 256 || H < 1 || H > 256 || C < 1 || C > 256 || D < 1 || D > 65536 ||
        nw != 20L + 16L * F + 4L * ((long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 20);
    const double *sd = mu + F;
    const float *W1 = (const float *)(sd + F);
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double fv[256];
    float acc[256], s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, fv);
        for (int j = 0; j < F; j++) fv[j] = (fv[j] - mu[j]) / sd[j];
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < F; j++) a += (float)fv[j] * W1[(long)j * H + u];
            acc[u] = a > 0.0 ? (float)a : 0.0f;
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float h = acc[u];
            for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```