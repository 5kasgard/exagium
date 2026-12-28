```hypothesis
Family: label-anofeat-mlp — a small MLP over 20 hand-crafted anomaly-detection features computed
from the 64-byte window (decoded samples): mean/std/min/max, first-difference stats (mean/max/std),
second-difference max and RMS (spike detectors), DFT magnitudes at k=1..6 plus a high-frequency
energy ratio and lag-1 autocorrelation (frequency-change detectors), a max prefix/suffix mean gap
(level-shift detector), and detrended-residual std/max. Why: the three injected anomaly types
(spike, level shift, frequency change) are each directly exposed by one of these statistics, while
label-linear's per-byte table must learn them implicitly from raw z-scored values and cannot see
positional/relational structure. Training is a deterministic Adam MLP (H=16) on standardized
features; the weights file stores feature standardization plus the two layers, and infer.c
recomputes the same features in C. Result showing failure: dev accuracy at or below label-linear's
(anomaly structure not captured better than the per-byte table), or reproduce non-determinism.
```
```python
"""label-anofeat-mlp: MLP over hand-crafted anomaly features for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features per window (samples decoded as x*8/255-4): mean, std, min, max, mean|d1|, max|d1|,
std d1, max|d2|, rms d2, |DFT| k=1..6, high-frequency energy ratio, lag-1 autocorr of d1,
max prefix/suffix mean gap, detrended residual std, max|residual|. Standardized; one ReLU
hidden layer (H=16) + softmax, Adam lr 3e-3, L2 1e-4, batch 64, epochs min(100, ceil(600000/n)).
Weights: int32 magic 0x31454641, d, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 16
MAGIC = 0x31454641
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    n, d = X.shape
    s = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    mean = s.mean(1)
    std = s.std(1)
    mn, mx = s.min(1), s.max(1)
    d1 = np.diff(s, axis=1)
    mad1 = np.abs(d1).mean(1)
    mxd1 = np.abs(d1).max(1)
    v1 = (d1 ** 2).mean(1)
    std1 = np.sqrt(v1)
    d2 = np.diff(s, 2, axis=1) if d >= 3 else np.zeros((n, 1))
    mx2 = np.abs(d2).max(1)
    rms2 = np.sqrt((d2 ** 2).mean(1))
    t = np.arange(d)
    mags = []
    for k in range(1, 7):
        ang = 2 * math.pi * k * t / d
        mags.append(np.hypot(s @ np.cos(ang), s @ np.sin(ang)))
    hi = np.zeros(n)
    for k in range(7, d // 2 + 1):
        ang = 2 * math.pi * k * t / d
        hi += (s @ np.cos(ang)) ** 2 + (s @ np.sin(ang)) ** 2
    tot = ((s - mean[:, None]) ** 2).sum(1)
    ratio = hi / (tot + 1e-9)
    lag1 = (d1[:, :-1] * d1[:, 1:]).sum(1) / (v1 * (d - 1) + 1e-9)
    cs = np.cumsum(s, axis=1)
    shift = np.zeros(n)
    for i in range(d - 1):
        m1 = cs[:, i + 1] / (i + 1)
        m2 = (cs[:, -1] - cs[:, i + 1]) / (d - i - 1)
        shift = np.maximum(shift, np.abs(m1 - m2))
    tc = t - t.mean()
    slope = ((s - mean[:, None]) @ tc) / (tc ** 2).sum()
    resid = s - mean[:, None] - slope[:, None] * tc
    rstd = resid.std(1)
    rmax = np.abs(resid).max(1)
    return np.stack([mean, std, mn, mx, mad1, mxd1, std1, mx2, rms2] + mags +
                    [ratio, lag1, shift, rstd, rmax], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X[:1]).shape[1]
    Ftr = feats(X)
    mu = Ftr.mean(0)
    sd = Ftr.std(0)
    sd[sd == 0] = 1.0
    Z = ((Ftr - mu) / sd).astype(np.float32)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<5i", MAGIC, d, F, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anofeat-mlp inference: ./infer weights.bin in.rec N
 * Recomputes the 20 anomaly features (identical order/definitions to train.py) from each d-byte
 * record, standardizes, runs one ReLU hidden layer, and writes the argmax class byte per record.
 * Weights: int32 magic 0x31454641, d, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x31454641
#define FMAX 64
#define DMAX 1024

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

static void features(const unsigned char *xb, int d, double *f) {
    double s[DMAX];
    int idx = 0;
    for (int i = 0; i < d; i++) s[i] = xb[i] * (8.0 / 255.0) - 4.0;
    double sum = 0, sumsq = 0, mn = s[0], mx = s[0];
    for (int i = 0; i < d; i++) {
        sum += s[i]; sumsq += s[i] * s[i];
        if (s[i] < mn) mn = s[i];
        if (s[i] > mx) mx = s[i];
    }
    double mean = sum / d;
    double var = sumsq / d - mean * mean;
    double std = var > 0 ? sqrt(var) : 0;
    f[idx++] = mean; f[idx++] = std; f[idx++] = mn; f[idx++] = mx;
    int n1 = d - 1;
    double mad1 = 0, mxd1 = 0, ss1 = 0, lagnum = 0;
    if (n1 > 0) {
        double prev = s[1] - s[0];
        for (int i = 0; i < n1; i++) {
            double v = s[i + 1] - s[i], a = fabs(v);
            mad1 += a; if (a > mxd1) mxd1 = a; ss1 += v * v;
            if (i > 0) lagnum += prev * v;
            prev = v;
        }
        mad1 /= n1;
    }
    f[idx++] = mad1; f[idx++] = mxd1; f[idx++] = n1 > 0 ? sqrt(ss1 / n1) : 0;
    int n2 = d - 2;
    double mxd2 = 0, ss2 = 0;
    if (n2 > 0) {
        for (int i = 0; i < n2; i++) {
            double v = s[i + 2] - 2 * s[i + 1] + s[i], a = fabs(v);
            if (a > mxd2) mxd2 = a; ss2 += v * v;
        }
    }
    f[idx++] = mxd2; f[idx++] = n2 > 0 ? sqrt(ss2 / n2) : 0;
    double tot = sumsq - d * mean * mean; if (tot < 0) tot = 0;
    double hi = 0;
    for (int k = 1; k <= 6 && k < d; k++) {
        double cs = 0, sn = 0;
        for (int i = 0; i < d; i++) {
            double a = 2.0 * M_PI * k * i / d;
            cs += s[i] * cos(a); sn += s[i] * sin(a);
        }
        f[idx++] = sqrt(cs * cs + sn * sn);
    }
    for (int k = 7; k <= d / 2 && k < d; k++) {
        double cs = 0, sn = 0;
        for (int i = 0; i < d; i++) {
            double a = 2.0 * M_PI * k * i / d;
            cs += s[i] * cos(a); sn += s[i] * sin(a);
        }
        hi += cs * cs + sn * sn;
    }
    f[idx++] = hi / (tot + 1e-9);
    f[idx++] = ss1 > 0 ? lagnum / (ss1 + 1e-9) : 0;
    double shift = 0;
    if (n1 > 0) {
        double csum = 0, cprev = 0;
        for (int i = 0; i < d - 1; i++) {
            csum += s[i];
            double m1 = csum / (i + 1);
            double m2 = (sum - csum) / (d - i - 1);
            double g = fabs(m1 - m2);
            if (g > shift) shift = g;
            cprev = csum;
        }
        (void)cprev;
    }
    f[idx++] = shift;
    double tc = (d - 1) / 2.0, den = 0, num = 0;
    for (int i = 0; i < d; i++) {
        double c = i - tc;
        den += c * c; num += c * (s[i] - mean);
    }
    double slope = den > 0 ? num / den : 0;
    double rss = 0, rmx = 0;
    for (int i = 0; i < d; i++) {
        double r = s[i] - mean - slope * (i - tc);
        rss += r * r;
        if (fabs(r) > rmx) rmx = fabs(r);
    }
    f[idx++] = sqrt(rss / d);
    f[idx++] = rmx;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], H = hd[3], C = hd[4];
    if (d < 3 || d > DMAX || F < 1 || F > FMAX || H < 1 || C < 1 || C > 256 ||
        nw != 20 + 4L * (2L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 5), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[FMAX];
    float h[H > 0 ? H : 1], sc[C > 0 ? C : 1];
    unsigned char out = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, d, f);
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < F; j++) {
                double s = sd[j] > 1e-12f ? sd[j] : 1.0f;
                a += ((f[j] - mu[j]) / s) * W1[(long)j * H + u];
            }
            h[u] = (float)(a > 0 ? a : 0);
        }
        for (int c = 0; c < C; c++) {
            double v = b2[c];
            for (int u = 0; u < H; u++) v += h[u] * W2[(long)u * C + c];
            sc[c] = (float)v;
        }
        int best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = c;
        out = (unsigned char)best;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```