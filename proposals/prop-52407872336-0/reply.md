```hypothesis
Family: featresid-mlp — hand-crafted residual/segment features + small MLP, exported as plain float weights (no byte tables).
The anomalies are structured: a spike is an extreme residual from a local fit, a level shift breaks the window into two
regimes (segment means/stds differ), a frequency change shows up in first-difference statistics and lag-1 autocorrelation
changing between halves. So 17 cheap deterministic features (4 segment means, 4 segment stds, mean/max |diff|, linear
slope, residual std, max |residual|, range, half-split mean|diff| difference, lag-1 autocorr difference, residual sign
changes) computed in double in both train.py and infer.c, z-scored with train stats stored in the weights, then a 16-unit
ReLU MLP trained with Adam. Cost should be ~a few hundred instructions per item (17 features + 16x2 MLP), far below
label-linear's 64x2 table lookups, and accuracy should beat label-linear's table model because the features match the
anomaly generative process. Failure signature: dev accuracy at or below label-linear, or train/dev feature drift in C.
```
```python
"""featresid-mlp: 17 hand-crafted residual/segment features per 64-byte window, z-scored, small ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Weights: int32 magic 0x41465431, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C].
Features are computed in float64 exactly as infer.c computes them in double."""
import json, math, struct, sys

import numpy as np

NF = 17
H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x41465431


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Xb):
    # Xb: (n, 64) uint8 -> (n, NF) float64
    x = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = x.shape[0]
    segs = x.reshape(n, 4, 16)
    f = [segs.mean(axis=2), segs.std(axis=2)]
    d = np.diff(x, axis=1)                      # (n, 63)
    f.append(np.abs(d).mean(axis=1, keepdims=True))
    f.append(np.abs(d).max(axis=1, keepdims=True))
    t = np.arange(64, dtype=np.float64)
    tc = t - t.mean()
    slope = (x * tc).sum(axis=1) / (tc * tc).sum()
    a = x.mean(axis=1)
    r = x - a[:, None] - slope[:, None] * tc    # residuals from linear fit
    f.append(slope[:, None])
    f.append(r.std(axis=1, keepdims=True))
    f.append(np.abs(r).max(axis=1, keepdims=True))
    f.append((x.max(axis=1) - x.min(axis=1))[:, None])
    # first-difference mean|.| per half (half2 - half1)
    h1 = np.abs(d[:, :32]).mean(axis=1)
    h2 = np.abs(d[:, 32:]).mean(axis=1)
    f.append((h2 - h1)[:, None])
    # lag-1 autocorrelation of diffs per half (c2 - c1)
    def lag1(dd):
        u = dd - dd.mean(axis=1, keepdims=True)
        return (u[:, :-1] * u[:, 1:]).sum(axis=1) / (
            np.sqrt((u[:, :-1] ** 2).sum(axis=1) * (u[:, 1:] ** 2).sum(axis=1)) + 1e-12)
    f.append((lag1(d[:, 32:]) - lag1(d[:, :32]))[:, None])
    # residual sign changes
    sgn = np.sign(r)
    f.append((np.abs(np.diff(sgn, axis=1)) > 0).sum(axis=1, keepdims=True).astype(np.float64))
    return np.concatenate(f, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Fm = features(X)
    mu = Fm.mean(axis=0)
    sd = Fm.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((Fm - mu) / sd).astype(np.float32)
    n = Z.shape[0]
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

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            a = z @ W1 + b1
            h = np.maximum(a, 0)
            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, NF, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* featresid-mlp: ./infer weights.bin in.rec N
 * Features (double, same as train.py float64): 4 seg means, 4 seg stds, mean|d|, max|d|, slope,
 * resid std, max|resid|, range, half mean|d| diff, half lag-1 autocorr diff, resid sign changes.
 * Weights: int32 magic 0x41465431, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 17
#define D 64
#define MAGIC 0x41465431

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

static double mean(const double *v, int n) {
    double s = 0; for (int i = 0; i < n; i++) s += v[i]; return s / n;
}

static double stddev(const double *v, int n, double m) {
    double s = 0; for (int i = 0; i < n; i++) s += (v[i] - m) * (v[i] - m);
    return sqrt(s / n);
}

static double lag1(const double *dd, int n) {
    double m = mean(dd, n);
    double num = 0, d0 = 0, d1 = 0;
    for (int i = 0; i + 1 < n; i++) {
        double u = dd[i] - m, w = dd[i + 1] - m;
        num += u * w; d0 += u * u; d1 += w * w;
    }
    return num / (sqrt(d0 * d1) + 1e-12);
}

static void features(const unsigned char *xb, double *f) {
    double x[D], r[D], d[D - 1], t[D];
    for (int i = 0; i < D; i++) { x[i] = xb[i] * (8.0 / 255.0) - 4.0; t[i] = i; }
    double tc = 0; for (int i = 0; i < D; i++) tc += t[i]; tc /= D;
    double tvar = 0; for (int i = 0; i < D; i++) tvar += (t[i] - tc) * (t[i] - tc);
    for (int s = 0; s < 4; s++) {
        double m = mean(x + s * 16, 16);
        f[s] = m;
        f[4 + s] = stddev(x + s * 16, 16, m);
    }
    for (int i = 0; i < D - 1; i++) d[i] = x[i + 1] - x[i];
    double ad = 0, mad = 0;
    for (int i = 0; i < D - 1; i++) { double a = fabs(d[i]); ad += a; if (a > mad) mad = a; }
    f[8] = ad / (D - 1);
    f[9] = mad;
    double num = 0, mx = 0, mn = 0;
    for (int i = 0; i < D; i++) { num += (x[i] - mean(x, D)) * (t[i] - tc); if (!i || x[i] > mx) mx = x[i]; if (!i || x[i] < mn) mn = x[i]; }
    double slope = num / tvar;
    double a = mean(x, D);
    for (int i = 0; i < D; i++) r[i] = x[i] - a - slope * (t[i] - tc);
    f[10] = slope;
    f[11] = stddev(r, D, mean(r, D));
    double mres = 0;
    for (int i = 0; i < D; i++) if (fabs(r[i]) > mres) mres = fabs(r[i]);
    f[12] = mres;
    f[13] = mx - mn;
    double h1 = 0, h2 = 0;
    for (int i = 0; i < 32; i++) h1 += fabs(d[i]);
    for (int i = 32; i < D - 1; i++) h2 += fabs(d[i]);
    f[14] = h2 / 31.0 - h1 / 32.0;
    f[15] = lag1(d + 32, 31) - lag1(d, 32);
    int zc = 0;
    for (int i = 0; i + 1 < D; i++) if ((r[i] > 0) != (r[i + 1] > 0)) zc++;
    f[16] = (double)zc;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t mg, F, H, C;
    memcpy(&mg, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&H, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (mg != MAGIC || F != NF || H < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * (F + F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF], acc[H], s[C];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        for (int h = 0; h < H; h++) {
            double a = b1[h];
            for (int j = 0; j < F; j++) a += ((f[j] - (double)mu[j]) / (double)sd[j]) * (double)W1[(long)j * H + h];
            acc[h] = a > 0 ? a : 0;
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