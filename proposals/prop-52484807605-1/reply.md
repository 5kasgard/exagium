```hypothesis
Family: label-anofeat — a residual-statistics detector. Instead of learning on raw bytes, compute per-window
hand-crafted anomaly features (clipped-sample count, max deviation from a 3-point median, max |first difference|,
half-window mean shift, second-difference/first-difference energy ratio, std, max |second difference|, mean |diff|),
standardize them on train, and fit a deterministic logistic regression on top. The three injected anomaly types
(spike, level shift, frequency change) are each nearly linearly separable in this feature space — spikes and level
shifts saturate bytes or produce extreme local curvature, frequency changes raise the roughness-energy ratio — while
pure noisy sinusoids keep all features small. Training is trivial (8 features, closed-form-ish GD), so train cost is
tiny and inference is ~8 passes over 64 bytes: far cheaper per item than the table family. Result that would show it
fails: dev accuracy at or below label-linear / majority floor, meaning the injected anomalies are not captured by
local residual statistics (e.g. a subtle frequency change indistinguishable in these features).
```

```python
"""label-anofeat: residual-statistics anomaly detector for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features per window (x = byte*8/255 - 4, i.e. the inverse of the card's byte quantization):
  0: count of clipped bytes (0 or 255)          4: sum d2^2 / (sum d1^2 + eps)  (roughness ratio)
  1: max |x[i] - median3(x)| (interior)         5: std(x)
  2: max |x[i+1]-x[i]|                          6: max |d2|
  3: |mean(x[32:]) - mean(x[:32])|              7: mean |d1|
Standardized on train, then L2 logistic regression by full-batch gradient descent.
weights.bin: int32 magic 0x414E4631, int32 d, int32 nfeat; float32 mu[nf], invsd[nf], w[nf], b."""
import json, struct, sys

import numpy as np

NF, SEED = 8, 1
ITERS, LR, L2 = 4000, 0.5, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(Xb):
    x = Xb.astype(np.float64) * 8.0 / 255.0 - 4.0
    d1 = np.diff(x, axis=1)
    d2 = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]
    med = np.median(np.stack([x[:, :-2], x[:, 1:-1], x[:, 2:]]), axis=0)
    out = np.zeros((len(x), NF))
    out[:, 0] = ((Xb == 0) | (Xb == 255)).sum(axis=1)
    out[:, 1] = np.abs(x[:, 1:-1] - med).max(axis=1)
    out[:, 2] = np.abs(d1).max(axis=1)
    out[:, 3] = np.abs(x[:, x.shape[1] // 2:].mean(1) - x[:, :x.shape[1] // 2].mean(1))
    out[:, 4] = (d2 ** 2).sum(1) / ((d1 ** 2).sum(1) + 1e-9)
    out[:, 5] = x.std(axis=1)
    out[:, 6] = np.abs(d2).max(axis=1)
    out[:, 7] = np.abs(d1).mean(axis=1)
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    w = np.zeros(NF)
    b = 0.0
    n = len(y)
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        gw = Z.T @ (p - y) / n + L2 * w
        gb = (p - y).mean()
        w -= LR * gw
        b -= LR * gb
    out = struct.pack("<3i", 0x414E4631, d, NF)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: residual-statistics anomaly detector. ./infer weights.bin in.rec N
 * Recomputes the 8 features (see train.py) per 64-byte window, z-scores with stored stats,
 * scores with logistic weights, emits class 1 if score > 0 else 0.
 * weights.bin: int32 magic 0x414E4631, int32 d, int32 nf, float32 mu[nf], invsd[nf], w[nf], b. */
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

static double median3(double a, double b, double c) {
    double t;
    if (a > b) { t = a; a = b; b = t; }
    if (b > c) { t = b; b = c; c = t; }
    return b; /* middle of three after two passes */
}

#define NF 8

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x414E4631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], nf = hd[2];
    if (nf != NF || d < 3 || nw != 12 + 4L * (3 * nf + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 3), *invsd = mu + nf, *w = invsd + nf;
    float bias; memcpy(&bias, w + nf, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *xx = malloc(sizeof(double) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xx[j] = xi[j] * 8.0 / 255.0 - 4.0;
        double f[NF] = {0};
        long clip = 0;
        for (int j = 0; j < d; j++) if (xi[j] == 0 || xi[j] == 255) clip++;
        f[0] = (double)clip;
        double m1 = 0;
        for (int j = 1; j < d - 1; j++) {
            double med = median3(xx[j - 1], xx[j], xx[j + 1]);
            double a = xx[j] - med; if (a < 0) a = -a;
            if (a > f[1]) f[1] = a;
            double g = xx[j + 1] - xx[j]; if (g < 0) g = -g;
            m1 += g;
            if (g > f[2]) f[2] = g;
        }
        m1 /= (d - 1); f[7] = m1;
        double h1 = 0, h2 = 0;
        for (int j = d / 2; j < d; j++) h2 += xx[j];
        for (int j = 0; j < d / 2; j++) h1 += xx[j];
        f[3] = h2 / (d - d / 2) - h1 / (d / 2); if (f[3] < 0) f[3] = -f[3];
        double s1 = 0, s2 = 0, mean = 0, var = 0, m2 = 0;
        for (int j = 0; j < d - 1; j++) s1 += (xx[j + 1] - xx[j]) * (xx[j + 1] - xx[j]);
        for (int j = 0; j < d - 2; j++) {
            double dd = xx[j + 2] - 2.0 * xx[j + 1] + xx[j];
            s2 += dd * dd;
            double a = dd; if (a < 0) a = -a;
            if (a > f[6]) f[6] = a;
        }
        f[4] = s2 / (s1 + 1e-9);
        for (int j = 0; j < d; j++) mean += xx[j];
        mean /= d;
        for (int j = 0; j < d; j++) { double e = xx[j] - mean; var += e * e; }
        f[5] = var / d;
        double score = bias;
        for (int j = 0; j < NF; j++) score += w[j] * ((f[j] - mu[j]) * invsd[j]);
        unsigned char out = score > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```