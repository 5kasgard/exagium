```hypothesis
Family: label-fftfeat — a 6-feature sinusoid-anomaly detector with a weighted logistic head. The card says windows
are 64-sample noisy sinusoids where the 10% positives carry (a) a single spike, (b) a level shift, or (c) a frequency
change. A per-byte linear/table model cannot express "one sample far from the local trend" or "energy at two
frequencies"; explicit features can. Features: max Laplacian residual (spike), max edge step, max two-segment mean
difference over 7 split points (level shift), spectral centroid, high-frequency energy ratio, and top-2 concentration
(frequency change). Fit weighted logistic regression (Adam, fixed seed) on z-scored features; tune only the decision
threshold on the card's tuning split (last 20% of train.in), then refit on all of train. Weights are 6 floats + bias,
so inference is a 64-point real DFT + 6 multiply-adds — far cheaper per item than any table/MLP family, and it should
beat label-linear's accuracy because the class boundary is nonlinear in the raw bytes. Falsifier: if dev accuracy of
this family is below label-linear's (the boundary is not captured by these features), or if tuning-split threshold
selection does not transfer to dev, the hypothesis fails.
```

```python
"""label-fftfeat: hand-crafted sinusoid-anomaly features + weighted logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features per 64-byte window (decoded x = byte/255*8 - 4):
  f0 max |x[j] - (x[j-1]+x[j+1])/2| (spike), f1 max |x[1]-x[0]|,|x[63]-x[62]| (edge spike),
  f2 max over splits {8..56} of |mean left - mean right| (level shift),
  f3 spectral centroid, f4 high-freq energy ratio (k>=6), f5 top-2 energy concentration (rfft of demeaned window).
Weights file: int32 magic 0x314D414E, int32 d, int32 F; float32 mu[F], inv_sd[F], w[F], b.
Class 1 iff b + w.z > 0; b already includes the threshold tuned on the tuning split (last 20% of train, file order)."""
import json, struct, sys

import numpy as np

SEED, ITERS, LR, L2, WCAP = 1, 4000, 0.05, 1e-3, 6.0
SPLITS = (8, 16, 24, 32, 40, 48, 56)
MAGIC = 0x314D414E


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    f0 = np.max(np.abs(v[:, 1:-1] - (v[:, :-2] + v[:, 2:]) / 2.0), axis=1)
    f1 = np.maximum(np.abs(v[:, 1] - v[:, 0]), np.abs(v[:, -1] - v[:, -2]))
    cm = np.cumsum(v, axis=1) / np.arange(1, v.shape[1] + 1)
    total = cm[:, -1] * v.shape[1]
    f2 = np.max([np.abs(cm[:, s - 1] - (total - cm[:, s - 1] * s) / (v.shape[1] - s)) for s in SPLITS], axis=0)
    vd = v - v.mean(axis=1, keepdims=True)
    P = np.abs(np.fft.rfft(vd, axis=1)) ** 2
    P[:, 0] = 0.0
    tot = P[:, 1:].sum(axis=1) + 1e-12
    k = np.arange(1, P.shape[1])
    f3 = np.sqrt((P[:, 1:] * (k ** 2)).sum(axis=1) / tot)
    f4 = P[:, 6:].sum(axis=1) / tot
    top2 = np.sort(P[:, 1:], axis=1)[:, -2:].sum(axis=1)
    f5 = top2 / tot
    return np.stack([f0, f1, f2, f3, f4, f5], axis=1)


def fit(F, y, pos_w, seed):
    rng = np.random.default_rng(seed)
    mu, sd = F.mean(0), F.std(0)
    inv = np.where(sd > 1e-9, 1.0 / np.where(sd > 1e-9, sd, 1.0), 0.0)
    Z = (F - mu) * inv
    w = np.zeros(F.shape[1])
    b = 0.0
    mw = np.zeros_like(w); vw = np.zeros_like(w); mb = vb = 0.0
    sw = np.float64(y) * pos_w + np.float64(1 - y)
    sw = sw / sw.sum()
    for t in range(1, ITERS + 1):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) * sw
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return mu, inv, w, b


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    n = len(y)
    n_pos = max(int((y == 1).sum()), 1)
    n_neg = n - n_pos
    pos_w = min(WCAP, max(1.0, n_neg / n_pos))
    # tuning split: last 20% of train.in, file order
    cut = n - n // 5
    mu, inv, w, b = fit(F[:cut], y[:cut], pos_w, SEED)
    s_tune = ((F[cut:] - mu) * inv) @ w + b
    best_t, best_acc = 0.0, -1.0
    for t in np.linspace(-3.0, 3.0, 601):
        acc = float(((s_tune > t).astype(np.float64) == y[cut:]).mean())
        if acc > best_acc:
            best_acc, best_t = acc, float(t)
    # refit on all of train with the same fixed settings
    mu, inv, w, b = fit(F, y, pos_w, SEED)
    b -= best_t
    out = struct.pack("<3i", MAGIC, X.shape[1], F.shape[1])
    out += mu.astype("<f4").tobytes() + inv.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + np.float32(b).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fftfeat inference: ./infer weights.bin in.rec N
 * Weight file: int32 magic 0x314D414E, int32 d(=64), int32 F; float32 mu[F], inv_sd[F], w[F], b.
 * Output: one byte per record, 1 iff b + w . ((f - mu) * inv_sd) > 0. libc + libm only. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXF 16

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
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

/* features of one d-byte window; returns F values */
static int feats(const unsigned char *xi, uint32_t d, double *f) {
    if (d < 8) return 1;
    double v[64];
    double mean = 0.0;
    for (uint32_t j = 0; j < d; j++) { v[j] = (double)xi[j] / 255.0 * 8.0 - 4.0; mean += v[j]; }
    mean /= (double)d;
    double f0 = 0.0;
    for (uint32_t j = 1; j + 1 < d; j++) {
        double r = fabs(v[j] - (v[j - 1] + v[j + 1]) / 2.0);
        if (r > f0) f0 = r;
    }
    double f1 = fabs(v[1] - v[0]); if (fabs(v[d - 1] - v[d - 2]) > f1) f1 = fabs(v[d - 1] - v[d - 2]);
    int sp[7] = {8, 16, 24, 32, 40, 48, 56};
    double f2 = 0.0;
    double total = mean * (double)d;
    for (int s = 0; s < 7; s++) {
        if (sp[s] >= (int)d) break;
        double lm = 0.0;
        for (int j = 0; j < sp[s]; j++) lm += v[j];
        lm /= (double)sp[s];
        double rm = (total - lm * (double)sp[s]) / (double)(d - sp[s]);
        double a = fabs(lm - rm);
        if (a > f2) f2 = a;
    }
    double P[33] = {0}, tot = 0.0;
    int K = d / 2;
    for (int k = 1; k <= K; k++) {
        double c = 0.0, s = 0.0;
        for (uint32_t j = 0; j < d; j++) {
            double ang = 2.0 * M_PI * (double)k * (double)j / (double)d;
            c += (v[j] - mean) * cos(ang);
            s += (v[j] - mean) * sin(ang);
        }
        P[k] = c * c + s * s;
        tot += P[k];
    }
    tot += 1e-12;
    double f3 = 0.0, f4 = 0.0, mx1 = 0.0, mx2 = 0.0, psum = 0.0;
    for (int k = 1; k <= K; k++) {
        f3 += P[k] * (double)k * (double)k;
        psum += P[k];
        if (P[k] > mx1) { mx2 = mx1; mx1 = P[k]; } else if (P[k] > mx2) { mx2 = P[k]; }
        if (k >= 6) f4 += P[k];
    }
    f3 = sqrt(f3 / (tot - 1e-12));
    f4 /= tot;
    double f5 = (mx1 + mx2) / tot;
    f[0] = f0; f[1] = f1; f[2] = f2; f[3] = f3; f[4] = f4; f[5] = f5;
    return 0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (int32_t)wb[3] << 24;
    int32_t d = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t F = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    if (magic != 0x314D414E || F < 1 || F > MAXF || d < 8 || nw != 12 + 4L * (3 * F) + 4) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12);
    const float *inv = mu + F;
    const float *w = inv + F;
    const float *bp = w + F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double fv[MAXF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((long)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        if (feats(xi, k, fv)) { fprintf(stderr, "bad record\n"); return 3; }
        double s = (double)*bp;
        for (int j = 0; j < F; j++) s += (double)w[j] * ((fv[j] - (double)mu[j]) * (double)inv[j]);
        unsigned char out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```