```hypothesis
Family: label-anofeat-mlp — a fixed, task-aware feature extractor for 64-sample anomaly windows (mean/std/range, first/second-difference stats, linear-detrend residual stats, rolling-mean deviation, 8 segment means and stds, Goertzel magnitudes at bins 2/4/8/16/32 plus a high/low energy ratio, kurtosis, lag-1 autocorrelation, half/quarter mean shifts), standardized, fed to a 1-hidden-layer ReLU MLP trained with Adam. Unlike label-linear's raw per-byte tables, these features directly encode spike (max residual/diff), level shift (segment means, half-diff) and frequency change (DFT bin ratio), the three anomaly types in the card, so a tiny model should separate them. Fail sign: dev accuracy not above label-linear's, or features cost more per item without an accuracy gain.
```

```python
"""label-anofeat-mlp: hand-crafted anomaly features + small ReLU MLP for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Weights: int32 magic 0x46454131, D, H, C; float32 mu[D], sd[D], W1[D*H], b1[H], W2[H*C], b2[C].
Features computed identically in infer.c (double precision, no fused ops)."""
import json, math, struct, sys
import numpy as np

D, H, C = 40, 16, 2
SEED, LR, L2, BATCH, EPOCHS = 1, 3e-3, 1e-4, 64, 300


def feats(x):
    v = x.astype(np.float64) * 8.0 / 255.0 - 4.0
    m, sd = v.mean(), v.std()
    f = [m, sd, v.min(), v.max(), v.max() - v.min()]
    d1 = np.diff(v)
    d2 = np.diff(v, 2)
    f += [np.abs(d1).mean(), np.abs(d1).max(), d1.std(),
          np.abs(d2).mean(), np.abs(d2).max()]
    t = np.arange(64) - 31.5
    slope = (t * v).sum() / (t * t).sum()
    r = v - (m + slope * t)
    f += [r.std(), np.abs(r).max()]
    rm = np.array([v[i:i + 8].mean() for i in range(57)])
    f.append(np.abs(np.diff(rm)).max())
    dev = 0.0
    for i in range(64):
        s = min(max(i - 4, 0), 56)
        dev = max(dev, abs(v[i] - rm[s]))
    f.append(dev)
    for s in range(8):
        f.append(v[s * 8:(s + 1) * 8].mean())
    for s in range(8):
        f.append(v[s * 8:(s + 1) * 8].std())
    mags = []
    for k in (2, 4, 8, 16, 32):
        ang = 2.0 * math.pi * k * np.arange(64) / 64.0
        re = (v * np.cos(ang)).sum()
        im = (v * np.sin(ang)).sum()
        mags.append(math.hypot(re, im) / 64.0)
    f += mags
    f.append((mags[3] + mags[4]) / (mags[0] + mags[1] + 1e-9))
    z = v - m
    m2 = (z * z).mean()
    m4 = (z ** 4).mean()
    f.append(m4 / (m2 * m2 + 1e-12) - 3.0)
    f.append((z[:-1] * z[1:]).sum() / (63.0 * m2 + 1e-12))
    f.append(v[32:].mean() - v[:32].mean())
    f.append(v[48:].mean() - v[:16].mean())
    return f


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X = np.array([feats(r) for r in recs])  # float64, n x 40
    n = len(recs)
    mu, sd = X.mean(0), X.std(0)
    sd[sd < 1e-12] = 1.0
    Z = (X - mu) / sd
    Y = np.eye(C, dtype=np.float64)[y]
    rng = np.random.default_rng(SEED)
    W1 = rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / D)
    b1 = np.zeros(H)
    W2 = rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)
    b2 = np.zeros(C)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            zb, yb = Z[idx], Y[idx]
            a = zb @ W1 + b1
            hact = np.maximum(a, 0.0)
            S = hact @ W2 + b2
            S = S - S.max(1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(1, keepdims=True)
            g = (P - yb) / len(yb)
            gh = (g @ W2.T) * (a > 0.0)
            grads = [zb.T @ gh + L2 * W1, gh.sum(0), hact.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x46454131, D, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat-mlp inference: ./infer weights.bin in.rec N
 * Recomputes the 40 anomaly features per 64-byte record (mirror of train.py),
 * standardizes with stored mean/sd, runs a small ReLU MLP, argmax class. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 40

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

static double v64[64];

static void feats(const unsigned char *x, double *f) {
    for (int i = 0; i < 64; i++) v64[i] = x[i] * 8.0 / 255.0 - 4.0;
    double m = 0, mn = v64[0], mx = v64[0];
    for (int i = 0; i < 64; i++) { m += v64[i]; if (v64[i] < mn) mn = v64[i]; if (v64[i] > mx) mx = v64[i]; }
    m /= 64.0;
    double sd = 0;
    for (int i = 0; i < 64; i++) sd += (v64[i] - m) * (v64[i] - m);
    sd = sqrt(sd / 64.0);
    double d1m = 0, d1x = 0, d1s = 0, d2m = 0, d2x = 0;
    double d1[63], d2[62];
    for (int i = 0; i < 63; i++) {
        d1[i] = v64[i + 1] - v64[i];
        d1m += fabs(d1[i]); if (fabs(d1[i]) > d1x) d1x = fabs(d1[i]);
        d1s += d1[i] * d1[i];
    }
    d1m /= 63.0; d1s = sqrt(d1s / 63.0 - d1m * d1m > 0 ? d1s / 63.0 - d1m * d1m : 0.0);
    for (int i = 0; i < 62; i++) {
        d2[i] = v64[i + 2] - 2.0 * v64[i + 1] + v64[i];
        d2m += fabs(d2[i]); if (fabs(d2[i]) > d2x) d2x = fabs(d2[i]);
    }
    d2m /= 62.0;
    double tb = 31.5, num = 0, den = 0;
    for (int i = 0; i < 64; i++) { double t = i - tb; num += t * v64[i]; den += t * t; }
    double slope = num / den, rstd = 0, rmax = 0;
    for (int i = 0; i < 64; i++) {
        double r = v64[i] - (m + slope * (i - tb));
        rstd += r * r; if (fabs(r) > rmax) rmax = fabs(r);
    }
    rstd = sqrt(rstd / 64.0);
    double rm[57], rmd[57];
    for (int i = 0; i < 57; i++) {
        double s = 0;
        for (int j = 0; j < 8; j++) s += v64[i + j];
        rm[i] = s / 8.0;
        if (i) { double dd = fabs(rm[i] - rm[i - 1]); rmd[i] = dd; }
    }
    double rgap = 0;
    for (int i = 1; i < 57; i++) if (rmd[i] > rgap) rgap = rmd[i];
    double dev = 0;
    for (int i = 0; i < 64; i++) {
        int s = i - 4; if (s < 0) s = 0; if (s > 56) s = 56;
        if (fabs(v64[i] - rm[s]) > dev) dev = fabs(v64[i] - rm[s]);
    }
    double segm[8], segs[8];
    for (int s = 0; s < 8; s++) {
        double sm = 0;
        for (int j = 0; j < 8; j++) sm += v64[s * 8 + j];
        sm /= 8.0; segm[s] = sm;
        double sv = 0;
        for (int j = 0; j < 8; j++) sv += (v64[s * 8 + j] - sm) * (v64[s * 8 + j] - sm);
        segs[s] = sqrt(sv / 8.0);
    }
    double mag[5], lo = 0, hi = 0;
    int ks[5] = {2, 4, 8, 16, 32};
    for (int b = 0; b < 5; b++) {
        double re = 0, im = 0;
        for (int i = 0; i < 64; i++) {
            double ang = 2.0 * M_PI * ks[b] * i / 64.0;
            re += v64[i] * cos(ang); im += v64[i] * sin(ang);
        }
        mag[b] = sqrt(re * re + im * im) / 64.0;
        if (b < 2) lo += mag[b]; if (b >= 3) hi += mag[b];
    }
    double m2 = sd * sd, m4 = 0;
    for (int i = 0; i < 64; i++) { double z = v64[i] - m; m4 += z * z * z * z; }
    m4 /= 64.0;
    double ac = 0;
    for (int i = 0; i < 63; i++) ac += (v64[i] - m) * (v64[i + 1] - m);
    double h1 = 0, h2 = 0, q1 = 0, q4 = 0;
    for (int i = 0; i < 32; i++) h1 += v64[i];
    for (int i = 32; i < 64; i++) h2 += v64[i];
    for (int i = 0; i < 16; i++) q1 += v64[i];
    for (int i = 48; i < 64; i++) q4 += v64[i];
    int o = 0;
    f[o++] = m; f[o++] = sd; f[o++] = mn; f[o++] = mx; f[o++] = mx - mn;
    f[o++] = d1m; f[o++] = d1x; f[o++] = d1s; f[o++] = d2m; f[o++] = d2x;
    f[o++] = rstd; f[o++] = rmax; f[o++] = rgap; f[o++] = dev;
    for (int s = 0; s < 8; s++) f[o++] = segm[s];
    for (int s = 0; s < 8; s++) f[o++] = segs[s];
    for (int b = 0; b < 5; b++) f[o++] = mag[b];
    f[o++] = (mag[3] + mag[4]) / (mag[0] + mag[1] + 1e-9);
    f[o++] = m4 / (m2 * m2 + 1e-12) - 3.0;
    f[o++] = ac / (63.0 * m2 + 1e-12);
    f[o++] = h2 / 32.0 - h1 / 32.0;
    f[o++] = q4 / 16.0 - q1 / 16.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    float *wf = (float *)slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, dd, H, C;
    memcpy(&magic, wf, 4); memcpy(&dd, wf + 1, 4); memcpy(&H, wf + 2, 4); memcpy(&C, wf + 3, 4);
    if (magic != 0x46454131 || dd != D || C != 2 || H < 1 || H > 4096 ||
        nw != 16L + 4L * (2L * D + (long)D * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = wf + 4, *sd = mu + D, *W1 = sd + D, *b1 = W1 + (long)D * H;
    const float *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[D], acc[H], s[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        feats(xi, f);
        for (int h = 0; h < H; h++) {
            double a = b1[h];
            for (int j = 0; j < D; j++)
                a += ((double)f[j] - (double)mu[j]) / (double)sd[j] * (double)W1[(long)j * H + h];
            acc[h] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < C; c++) {
            double v = b2[c];
            for (int h = 0; h < H; h++) v += acc[h] * (double)W2[(long)h * C + c];
            s[c] = v;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```