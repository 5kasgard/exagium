```hypothesis
Family: label-resid — a residual-feature detector. Each 64-byte window is decoded to signal
values, smoothed with a low-order DCT-II basis (K low frequencies), and the anomaly is
characterized by translation-invariant residual statistics: residual mean, RMS, max |residual|,
max residual jump (spike), max prefix/suffix mean gap (level shift), residual/raw energy ratio
and max raw jump (frequency change / spike). A logistic regression on these ~7 standardized
features is trained on the labels; K (smoothing order) is tuned on the last 20% of train.in.
Why it should work: spikes, level shifts and frequency changes all create large, localized or
broadband residuals against a smooth fit, features a per-byte linear table must learn across all
64 positions and phases at once. Cost per item is a few hundred flops, far below a table model.
Failure mode: if dev accuracy of the tuned residual model does not beat label-linear (or clearly
match it at much lower ns/item), the smooth-fit residual hypothesis is wrong for this generator.
```

```python
"""label-resid: residual-feature anomaly detector for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Each window is decoded to doubles (b*8/255 - 4), smoothed with the first K orthonormal
DCT-II basis functions; 7 translation-invariant residual features feed a logistic
regression (full-batch GD, zero init, no randomness). K is tuned on the last 20% of
train.in (file order), then the final model is fit on all of train.
weights.bin: int32 magic 0x52455331, d, K, F; float64 mu[F], sd[F], w[F+1]."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x52455331
F = 7
KS = (2, 3, 4, 6)
LR, ITERS, L2 = 0.5, 4000, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def cos_table(d, K):
    i = np.arange(d, dtype=np.float64)
    k = np.arange(K, dtype=np.float64).reshape(-1, 1)
    return np.cos(math.pi * (2.0 * i + 1.0) * k / (2.0 * d))


def alpha(K):
    a = np.full(K, math.sqrt(2.0 / 64.0))
    a[0] = math.sqrt(1.0 / 64.0)
    return a


def features(V, K):
    n, d = V.shape
    B = cos_table(d, K)
    a = alpha(K)
    coef = (V * B) @ a
    S = coef @ (a[:, None] * B)
    R = V - S
    f = np.empty((n, F), dtype=np.float64)
    f[:, 0] = R.mean(1)
    f[:, 1] = np.sqrt((R * R).mean(1))
    f[:, 2] = np.abs(R).max(1)
    f[:, 3] = np.abs(np.diff(R, axis=1)).max(1)
    cs = np.cumsum(R, axis=1)
    tot = cs[:, -1:]
    idx = np.arange(8, 57)
    left = cs[:, idx - 1] / idx
    right = (tot - cs[:, idx - 1]) / (d - idx)
    f[:, 4] = np.abs(right - left).max(1)
    er = ((V - V.mean(1, keepdims=True)) ** 2).mean(1)
    f[:, 5] = (R * R).mean(1) / (er + 1e-9)
    f[:, 6] = np.abs(np.diff(V, axis=1)).max(1)
    return f


def fit_logistic(Ft, y):
    mu = Ft.mean(0)
    sd = Ft.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Z = (Ft - mu) / sd
    Z = np.concatenate([Z, np.ones((len(Z), 1))], axis=1)
    w = np.zeros(Z.shape[1], dtype=np.float64)
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -60, 60)))
        g = Z.T @ (p - y) / len(y) + L2 * w
        w -= LR * g
    return mu, sd, w


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = len(V)
    split = n - n // 5  # last 20% of train.in, file order = tuning split
    best_k, best_acc = KS[0], -1.0
    for K in KS:
        Ft = features(V, K)
        mu, sd, w = fit_logistic(Ft[:split], y[:split])
        Z = (Ft[split:] - mu) / sd
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w[:-1] + w[-1], -60, 60)))
        acc = ((p > 0.5).astype(np.float64) == y[split:]).mean()
        if acc > best_acc:
            best_k, best_acc = K, acc
    Ft = features(V, best_k)
    mu, sd, w = fit_logistic(Ft, y)
    out = struct.pack("<4i", MAGIC, 64, best_k, F)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes() + w.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N
 * Recomputes the 7 residual features (DCT-II smooth of order K, see train.py) in double,
 * z-scores them with stored stats, applies the logistic weights, thresholds at 0.5.
 * weights.bin: int32 magic 0x52455331, d(=64), K, F(=7); float64 mu[F], sd[F], w[F+1]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 7
#define MAGIC 0x52455331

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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || (wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24) != MAGIC) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t d, K, nf;
    memcpy(&d, wb + 4, 4); memcpy(&K, wb + 8, 4); memcpy(&nf, wb + 12, 4);
    if (nf != F || K < 1 || K > 31 || d < 2 || d > 65536 ||
        nw != 16 + sizeof(double) * (3L * F + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 16);
    const double *sd = mu + F;
    const double *w  = sd + F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *v   = malloc(sizeof(double) * (size_t)d);
    double *r   = malloc(sizeof(double) * (size_t)d);
    double *cs  = malloc(sizeof(double) * (size_t)d);
    double *cosk = malloc(sizeof(double) * (size_t)K * d); /* cos(pi*(2i+1)k/(2d)) */
    double *ck  = malloc(sizeof(double) * (size_t)K);
    for (int k = 0; k < K; k++)
        for (int i = 0; i < d; i++)
            cosk[(long)k * d + i] = cos(M_PI * (2.0 * i + 1.0) * k / (2.0 * d));
    for (long i = 0; i < N; i++) {
        uint32_t klen; const unsigned char *xi = next_rec(x, nx, &pos, &klen);
        if ((int)klen != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, klen, d); return 3; }
        double mean = 0.0;
        for (int j = 0; j < d; j++) { v[j] = xi[j] * (8.0 / 255.0) - 4.0; mean += v[j]; }
        mean /= d;
        for (int k = 0; k < K; k++) {
            double s = 0.0, a = k == 0 ? sqrt(1.0 / d) : sqrt(2.0 / d);
            for (int j = 0; j < d; j++) s += v[j] * cosk[(long)k * d + j];
            ck[k] = s * a;
        }
        for (int j = 0; j < d; j++) {
            double s = 0.0;
            for (int k = 0; k < K; k++) {
                double a = k == 0 ? sqrt(1.0 / d) : sqrt(2.0 / d);
                s += ck[k] * a * cosk[(long)k * d + j];
            }
            r[j] = v[j] - s;
        }
        double fm = 0.0, e2 = 0.0, mx = 0.0, jump = 0.0, lgap = 0.0, eres = 0.0, vjump = 0.0;
        cs[0] = r[0];
        for (int j = 1; j < d; j++) cs[j] = cs[j - 1] + r[j];
        double eraw = 0.0;
        for (int j = 0; j < d; j++) {
            double dv = v[j] - mean;
            eraw += dv * dv;
            fm += r[j]; e2 += r[j] * r[j];
            if (fabs(r[j]) > mx) mx = fabs(r[j]);
            if (j) {
                double dr = fabs(r[j] - r[j - 1]);
                if (dr > jump) jump = dr;
                double dv = fabs(v[j] - v[j - 1]);
                if (dv > vjump) vjump = dv;
            }
        }
        fm /= d; e2 /= d; eraw /= d;
        eres = e2 / (eraw + 1e-9);
        for (int i2 = 8; i2 <= 56 && i2 < d; i2++) {
            double left = cs[i2 - 1] / i2;
            double right = (cs[d - 1] - cs[i2 - 1]) / (d - i2);
            double g = fabs(right - left);
            if (g > lgap) lgap = g;
        }
        double f[F];
        f[0] = fm; f[1] = sqrt(e2); f[2] = mx; f[3] = jump;
        f[4] = lgap; f[5] = eres; f[6] = vjump;
        double z = w[F];
        for (int j = 0; j < F; j++) z += w[j] * ((f[j] - mu[j]) / sd[j]);
        unsigned char cls = z > 0.0 ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```