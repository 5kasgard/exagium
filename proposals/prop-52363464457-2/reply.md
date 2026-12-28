```hypothesis
Family: statfeat-mlp — a 20-dimensional hand-crafted anomaly-statistic feature vector per 64-sample window
(mean, std, min/max, first/second-difference stats, smooth-3 residual stats, linear-fit slope/residual,
lag-1 autocorrelation, DFT magnitudes at 1–4 cycles, high-frequency energy, moving-mean-8 range), standardized,
fed to one 16-unit ReLU hidden layer trained with Adam.
Rationale: injected anomalies (spike ±8 sd, level shift, frequency change) are exactly what these statistics
expose, while the clean windows are smooth sinusoids with tiny residuals; a small MLP on whitened features
should separate them far better than a linear model on raw bytes (label-linear), at ~1–2k instructions/item
(features ≈ a few hundred flops + 16×20 MLP), i.e. match-or-beat resmlp accuracy at ~30× lower cost.
Prior art agrees: anofeat/sigfeat reached 0.9815 with feature sets like this, and none of the 566 later
answers beat 0.9860 — a dev accuracy ≥ 0.985 at < 10k ins/item would confirm; dev ≤ 0.975 or infer/train
feature mismatch (exit 3 / garbage) would refute.
```

```python
"""statfeat-mlp: 20 anomaly-statistic features per 64-byte window -> standardized -> 16-unit ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Weights: int32 magic 0x414E4F31, F=20, H=16, C=classes; float32 mu[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C].
Feature code mirrors infer.c exactly (same order of operations, double precision)."""
import json, math, struct, sys

import numpy as np

F, H = 20, 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Xu):
    Xd = Xu.astype(np.float64) * 8.0 / 255.0 - 4.0
    n = Xd.shape[0]
    m = Xd.mean(1)
    sd = Xd.std(1)
    mn = Xd.min(1)
    mx = Xd.max(1)
    d1 = Xd[:, 1:] - Xd[:, :-1]
    ad1 = np.abs(d1)
    d2 = Xd[:, 2:] - 2.0 * Xd[:, 1:-1] + Xd[:, :-2]
    h1 = Xd[:, :32].mean(1)
    h2 = Xd[:, 32:].mean(1)
    s = np.empty_like(Xd)
    s[:, 0] = (Xd[:, 0] + Xd[:, 1]) / 2.0
    s[:, -1] = (Xd[:, -1] + Xd[:, -2]) / 2.0
    s[:, 1:-1] = (Xd[:, :-2] + Xd[:, 1:-1] + Xd[:, 2:]) / 3.0
    r = Xd - s
    ii = np.arange(64, dtype=np.float64)
    im = 31.5
    iv = ((ii - im) ** 2).sum()
    b = ((Xd - m[:, None]) * (ii - im)).sum(1) / iv
    a0 = m - b * im
    e = Xd - (a0[:, None] + b[:, None] * ii)
    num = ((Xd[:, :-1] - m[:, None]) * (Xd[:, 1:] - m[:, None])).sum(1)
    den = ((Xd - m[:, None]) ** 2).sum(1)
    c1 = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
    mags = []
    for k in range(1, 5):
        ang = 2.0 * math.pi * k / 64.0
        ph = np.arange(64) * ang
        re = (Xd * np.cos(ph)).sum(1)
        iq = (Xd * np.sin(ph)).sum(1)
        mags.append(np.sqrt(re * re + iq * iq) / 32.0)
    cs = np.zeros((n, 65))
    cs[:, 1:] = np.cumsum(Xd, axis=1)
    w8 = (cs[:, 8:] - cs[:, :-8]) / 8.0
    mmr = w8.max(1) - w8.min(1)
    hf = np.sqrt((d2 * d2).mean(1))
    return np.stack([m, sd, mn, mx, ad1.mean(1), ad1.max(1), d1.std(1),
                     np.abs(d2).max(1), h1 - h2, np.abs(r).max(1), r.std(1),
                     b, e.std(1), c1] + mags + [hf, mmr], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Fx = features(X)
    mu = Fx.mean(0)
    sdv = Fx.std(0)
    sdv = np.where(sdv > 0, sdv, 1.0)
    Z = ((Fx - mu) / sdv).astype(np.float32)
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
        for s0 in range(0, n, BATCH):
            idx = order[s0:s0 + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                mst, vst = state[i]
                mst *= 0.9
                mst += 0.1 * gr
                vst *= 0.999
                vst += 0.001 * gr * gr
                p -= LR * (mst / (1 - 0.9 ** t)) / (np.sqrt(vst / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x414E4F31, F, H, C)
    out += mu.astype("<f4").tobytes() + sdv.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* statfeat-mlp inference: ./infer weights.bin in.rec N
 * Recomputes the same 20 features as train.py (double precision), standardizes, 16-unit ReLU MLP,
 * argmax class (first max wins). Output: one byte per record. N = 0 is start-up only. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 20
#define PI 3.141592653589793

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

static void features(const unsigned char *xb, double *f) {
    double x[64], sm[64], d1[63];
    int j;
    for (j = 0; j < 64; j++) x[j] = xb[j] * 8.0 / 255.0 - 4.0;
    double m = 0; for (j = 0; j < 64; j++) m += x[j]; m /= 64.0;
    double v = 0; for (j = 0; j < 64; j++) { double t = x[j] - m; v += t * t; }
    double sd = sqrt(v / 64.0);
    double mn = x[0], mx = x[0];
    for (j = 1; j < 64; j++) { if (x[j] < mn) mn = x[j]; if (x[j] > mx) mx = x[j]; }
    double ad1s = 0, ad1m = 0, d1s = 0;
    for (j = 0; j < 63; j++) {
        d1[j] = x[j + 1] - x[j];
        double a = fabs(d1[j]);
        ad1s += a; if (a > ad1m) ad1m = a; d1s += d1[j];
    }
    double d1mu = d1s / 63.0, d1v = 0;
    for (j = 0; j < 63; j++) { double t = d1[j] - d1mu; d1v += t * t; }
    double d1sd = sqrt(d1v / 63.0);
    double d2m = 0, hfv = 0;
    for (j = 0; j < 62; j++) {
        double d2 = x[j + 2] - 2.0 * x[j + 1] + x[j];
        double a = fabs(d2);
        if (a > d2m) d2m = a;
        hfv += d2 * d2;
    }
    double hf = sqrt(hfv / 62.0);
    double h1 = 0, h2 = 0;
    for (j = 0; j < 32; j++) { h1 += x[j]; h2 += x[j + 32]; }
    h1 /= 32.0; h2 /= 32.0;
    sm[0] = (x[0] + x[1]) / 2.0; sm[63] = (x[62] + x[63]) / 2.0;
    for (j = 1; j < 63; j++) sm[j] = (x[j - 1] + x[j] + x[j + 1]) / 3.0;
    double rmax = 0, rs = 0, rv = 0;
    for (j = 0; j < 64; j++) {
        double r = x[j] - sm[j];
        double a = fabs(r);
        if (a > rmax) rmax = a;
        rs += r;
    }
    double rmu = rs / 64.0;
    for (j = 0; j < 64; j++) { double r = x[j] - sm[j] - rmu; rv += r * r; }
    double rsd = sqrt(rv / 64.0);
    double im = 31.5, iv = 0, cov = 0;
    for (j = 0; j < 64; j++) { double t = j - im; iv += t * t; cov += (x[j] - m) * t; }
    double b = cov / iv, a0 = m - b * im;
    double es = 0, ev = 0;
    for (j = 0; j < 64; j++) es += x[j] - a0 - b * j;
    double emu = es / 64.0;
    for (j = 0; j < 64; j++) { double e = x[j] - a0 - b * j - emu; ev += e * e; }
    double esd = sqrt(ev / 64.0);
    double num = 0, den = 0;
    for (j = 0; j < 64; j++) {
        double t = x[j] - m;
        den += t * t;
        if (j < 63) num += t * (x[j + 1] - m);
    }
    double c1 = den > 0 ? num / den : 0.0;
    double mg[4];
    int k;
    for (k = 1; k <= 4; k++) {
        double ang = 2.0 * PI * k / 64.0, re = 0, iq = 0;
        for (j = 0; j < 64; j++) {
            double ph = j * ang;
            re += x[j] * cos(ph);
            iq += x[j] * sin(ph);
        }
        mg[k - 1] = sqrt(re * re + iq * iq) / 32.0;
    }
    double cs[65];
    cs[0] = 0.0;
    for (j = 0; j < 64; j++) cs[j + 1] = cs[j] + x[j];
    double wmin = 1e300, wmax = -1e300;
    for (j = 0; j <= 56; j++) {
        double w = (cs[j + 8] - cs[j]) / 8.0;
        if (w < wmin) wmin = w;
        if (w > wmax) wmax = w;
    }
    f[0] = m; f[1] = sd; f[2] = mn; f[3] = mx;
    f[4] = ad1s / 63.0; f[5] = ad1m; f[6] = d1sd; f[7] = d2m;
    f[8] = h1 - h2; f[9] = rmax; f[10] = rsd; f[11] = b; f[12] = esd; f[13] = c1;
    f[14] = mg[0]; f[15] = mg[1]; f[16] = mg[2]; f[17] = mg[3];
    f[18] = hf; f[19] = wmax - wmin;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int f = hd[1], Hh = hd[2], C = hd[3];
    if (f != F || Hh < 1 || C != 2 ||
        nw != 16 + 4L * (2L * f + (long)f * Hh + Hh + (long)Hh * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sdv = mu + f;
    const float *W1 = sdv + f, *b1 = W1 + (long)f * Hh, *W2 = b1 + Hh, *b2 = W2 + (long)Hh * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double ft[F];
    float acc[64], s[2];
    unsigned char best;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, ft);
        for (int u = 0; u < Hh; u++) {
            double a = b1[u];
            for (int j = 0; j < F; j++) a += (float)((ft[j] - mu[j]) / sdv[j]) * W1[(long)j * Hh + u];
            acc[u] = a > 0.0f ? a : 0.0f;
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < Hh; u++)
            for (int c = 0; c < C; c++) s[c] += acc[u] * W2[(long)u * C + c];
        best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```