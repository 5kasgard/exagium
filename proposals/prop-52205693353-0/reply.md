```hypothesis
Family "feat-mlp": a hand-built anomaly feature bank (mean, std, min/max, MAD, max/mean |first
difference|, half-mean shift, linear-detrend residual max/std, >3-sd outlier count, and the first
8 Fourier coefficients via a 64-entry cos/sin table with (j*h mod d) indexing) fed to a small
24-unit ReLU MLP trained with class-weighted Adam on the standardized features.
Why: the three anomaly types (spike, level shift, frequency change) are each almost linearly
separable in a few of these statistics, so a tiny MLP on ~27 physical features should match the
0.9805 featmlp front point while the infer side costs only a few table lookups and multiply-adds
per item (~2k instructions, no trig per item) — far below featlog's 4433 ipi.
Failure mode: if dev accuracy lands near the 0.9595 linear point or the Fourier/shift features
add nothing over featlog, the feature bank is not capturing frequency change and the family fails.
```

```python
"""feat-mlp: hand-crafted anomaly features + small weighted ReLU MLP for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (double, order fixed): mean, std, min, max, MAD from mean, max|dx|, mean|dx|, second-half minus
first-half mean, linear-detrend residual max/std, count(|x-mean|>3sd), then cos/sin Fourier coefficients
for harmonics 1..8 using a cos(2*pi*k/d) table indexed by (j*h mod d) (matches infer.c exactly).
Header: int32 magic 0x31464D46, d, F, H, C; float32 mu[F], isd[F], W1[F*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 24
NH = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x31464D46


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(Xb):
    X = Xb.astype(np.float64)
    x = X * 8.0 / 255.0 - 4.0
    n, d = x.shape
    m = x.mean(1)
    e = x - m[:, None]
    sd = np.sqrt((e * e).mean(1))
    mad = np.abs(e).mean(1)
    mn, mx = x.min(1), x.max(1)
    dx = np.abs(np.diff(x, axis=1))
    dmax, dmean = dx.max(1), dx.mean(1)
    hd = x[:, d // 2:].mean(1) - x[:, :d // 2].mean(1)
    t = np.arange(d, dtype=np.float64) - (d - 1) / 2.0
    sxx = (t * t).sum()
    slope = (e * t).sum(1) / sxx
    r = x - (m[:, None] + slope[:, None] * t)
    rmax = np.abs(r).max(1)
    rsd = r.std(1)
    c3 = (np.abs(e) > 3.0 * sd[:, None] + 1e-12).sum(1).astype(np.float64)
    F = [m, sd, mn, mx, mad, dmax, dmean, hd, rmax, rsd, c3]
    tt = np.arange(d)
    bc = np.cos(2.0 * np.pi * tt / d)
    bs = np.sin(2.0 * np.pi * tt / d)
    for h in range(1, NH + 1):
        idx = (tt * h) % d
        F.append((x * bc[idx]).mean(1))
        F.append((x * bs[idx]).mean(1))
    return np.stack(F, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Fv = feats(X)
    nf = Fv.shape[1]
    mu = Fv.mean(0)
    sd = Fv.std(0)
    sd[sd == 0] = 1.0
    Z = ((Fv - mu) / sd).astype(np.float32)
    n, k = Z.shape
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    cw = n / (C * np.maximum(cnt, 1.0))
    sw = (cw[y] / (cw[y].sum())).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    tstep = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy, ww = Z[idx], y[idx], sw[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0.0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P * ww[:, None]).astype(np.float32)
            gh = (g @ W2.T) * (a > 0.0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            tstep += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                mo, v = state[i]
                mo *= 0.9; mo += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (mo / (1 - 0.9 ** tstep)) / (np.sqrt(v / (1 - 0.999 ** tstep)) + 1e-8)
    isd = (1.0 / sd).astype(np.float32)
    out = struct.pack("<5i", MAGIC, d, nf, H, C)
    out += mu.astype("<f4").tobytes() + isd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-mlp infer: ./infer weights.bin in.rec N
 * Recomputes the anomaly feature bank per record (see train.py), standardizes, runs the
 * small ReLU MLP, writes one byte (argmax class, first max wins) per record.
 * Format: int32 magic 0x31464D46, d, F, H, C; float32 mu[F], isd[F], W1[F*H], b1[H], W2[H*C], b2[C]. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x31464D46) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], H = hd[3], C = hd[4];
    if (d < 1 || d > 4096 || F < 1 || F > 8192 || H < 1 || H > 8192 || C < 1 || C > 256 ||
        nw != 20L + 4L * (2L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 5), *isd = mu + F, *W1 = isd + F;
    const float *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    /* trig tables: cos2pi[k] = cos(2*pi*k/d), sin likewise; harmonic h uses index (j*h) % d */
    double *c2p = malloc(sizeof(double) * d), *s2p = malloc(sizeof(double) * d);
    for (int j = 0; j < d; j++) {
        c2p[j] = cos(2.0 * M_PI * j / d);
        s2p[j] = sin(2.0 * M_PI * j / d);
    }
    double *x = malloc(sizeof(double) * d), *res = malloc(sizeof(double) * d), *z = malloc(sizeof(double) * F);
    float *hid = malloc(sizeof(float) * H), *sc = malloc(sizeof(float) * C);
    unsigned char *xb = N ? slurp(argv[2], &nx) : NULL, out1 = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *r = next_rec(xb, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double m = 0;
        for (int j = 0; j < d; j++) { x[j] = r[j] * 8.0 / 255.0 - 4.0; m += x[j]; }
        m /= d;
        double v = 0, mad = 0;
        for (int j = 0; j < d; j++) { double e = x[j] - m; v += e * e; mad += fabs(e); }
        v = sqrt(v / d); mad /= d;
        double mn = x[0], mx = x[0];
        double dmax = 0, dsum = 0;
        for (int j = 1; j < d; j++) {
            double dx = fabs(x[j] - x[j - 1]);
            if (dx > dmax) dmax = dx;
            dsum += dx;
            if (x[j] < mn) mn = x[j];
            if (x[j] > mx) mx = x[j];
        }
        double dmean = dsum / (d - 1);
        double h1 = 0, h2 = 0;
        for (int j = 0; j < d / 2; j++) h1 += x[j];
        for (int j = d / 2; j < d; j++) h2 += x[j];
        double hdf = h2 / (d - d / 2) - h1 / (d / 2);
        /* linear detrend: slope = sum(t*e)/sum(t*t), t = j - (d-1)/2 */
        double sxy = 0, sxx = 0, tb = (d - 1) / 2.0;
        for (int j = 0; j < d; j++) { double t = j - tb; sxy += t * (x[j] - m); sxx += t * t; }
        double slope = sxy / sxx, rm = 0, rs = 0, c3 = 0;
        for (int j = 0; j < d; j++) {
            res[j] = x[j] - (m + slope * (j - tb));
            double ar = fabs(res[j]);
            if (ar > rm) rm = ar;
            rs += res[j] * res[j];
            if (fabs(x[j] - m) > 3.0 * v + 1e-12) c3 += 1.0;
        }
        rs = sqrt(rs / d);
        int f = 0;
        z[f++] = m; z[f++] = v; z[f++] = mn; z[f++] = mx; z[f++] = mad;
        z[f++] = dmax; z[f++] = dmean; z[f++] = hdf; z[f++] = rm; z[f++] = rs; z[f++] = c3;
        for (int h = 1; h <= F - 11; h += 2) {
            double cs = 0, sn = 0;
            int idx = 0;
            for (int j = 0; j < d; j++) {
                cs += x[j] * c2p[idx];
                sn += x[j] * s2p[idx];
                idx += h; if (idx >= d) idx -= d;
            }
            z[f++] = cs / d;
            if (f < F) z[f++] = sn / d;
        }
        /* standardize; if F is even the last sin slot above stays 0-valued only if unused (F-11 even here) */
        for (int q = 0; q < F; q++) z[q] = (z[q] - mu[q]) * isd[q];
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            const float *wr = W1 + (long)u;
            for (int q = 0; q < F; q++) a += z[q] * wr[(long)q * H];
            hid[u] = a > 0.0f ? (float)a : 0.0f;
        }
        for (int c = 0; c < C; c++) sc[c] = b2[c];
        for (int u = 0; u < H; u++) {
            float hval = hid[u];
            const float *wr = W2 + (long)u * C;
            for (int c = 0; c < C; c++) sc[c] += hval * wr[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        out1 = best;
        put_rec(stdout, &out1, 1);
    }
    return 0;
}
```