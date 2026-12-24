```hypothesis
Family: label-featlog — handcrafted anomaly features (level shift, spikes, curvature, spectral shape) + L2 logistic regression.
Why: the three anomaly types (spike ±8sd, level shift 6sd, frequency change) are each directly visible in cheap time-domain
statistics (half-window mean gap, max neighbour deviation, max |1st/2nd difference|) and in a 32-bin DFT (peak bin, peak/noise
ratio, per-bin log power). A linear model on standardized features should separate these far better than raw-byte linear
(logistic on bytes must learn the sinusoid shape from scratch), while inference is O(d + 32·d) flops — comparable or cheaper
than the table family. No RNG, so byte-identical weights on retrain. Failure mode: if the "frequency change" is random-phase
and lands in normal frequency range and spikes are rarer than 10%, gains may vanish; if dev accuracy ≤ label-linear's, the
family does not help.
```

```python
"""label-featlog: handcrafted anomaly features + L2 logistic regression for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features (double): window mean; last-half minus first-half mean; window std; max/mean |1st diff|;
max/std of 2nd diff; max |v[i] - (v[i-1]+v[i+1])/2|; max DFT bin / high-frequency noise power; argmax bin;
log1p(P_k/noise) for k=1..12. Weights file: int32 magic 0x46454331, d, NF, C; float32 mu[NF], sd[NF],
W[NF][2], b[2] (binary logistic duplicated as two-class scores)."""
import json, struct, sys

import numpy as np

MAGIC = 0x46454331
D, NF, C = 64, 22, 2
STEPS, LR, L2 = 4000, 0.5, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = (X.astype(np.float64) - 127.5) / 31.875
    t = np.arange(D)
    ang = 2 * np.pi * np.arange(1, 33)[:, None] * t[None, :] / D
    cos, sin = np.cos(ang), np.sin(ang)
    P = (v @ cos.T) ** 2 + (v @ sin.T) ** 2
    noise = P[:, 15:].mean(1) + 1e-12
    h = np.log1p(P[:, :12] / noise[:, None])
    f = [v.mean(1),
         v[:, 32:].mean(1) - v[:, :32].mean(1),
         v.std(1)]
    d1 = np.diff(v, axis=1)
    d2 = np.diff(d1, axis=1)
    f += [np.abs(d1).max(1),
          np.abs(d1).mean(1),
          np.abs(d2).max(1),
          d2.std(1),
          np.abs(v[:, 1:-1] - (v[:, :-2] + v[:, 2:]) / 2).max(1),
          P.max(1) / noise,
          P.argmax(1).astype(np.float64)]
    f += list(h.T)
    return np.column_stack(f)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = feats(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    n = len(y)
    npos = max((y == 1).sum(), 1)
    nneg = max(n - (y == 1).sum(), 1)
    wp, wn = 0.5 * n / npos, 0.5 * n / nneg
    sw = np.where(y == 1, wp, wn)
    w = np.zeros(NF)
    b = 0.0
    for _ in range(STEPS):
        s = np.clip(Z @ w + b, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-s))
        g = sw * (p - y)
        gw = (Z.T @ g) / n + L2 * w
        gb = g.mean()
        w -= LR * gw
        b -= LR * gb
    W = np.stack([-w, w], axis=1)          # class 0, class 1 scores
    bb = np.array([-b, b])
    out = struct.pack("<4i", MAGIC, D, NF, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + bb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlog: ./infer weights.bin in.rec N
 * Recomputes the same features as train.py (double precision) and applies the stored
 * standardized logistic regression. Output record: one byte, the argmax class (first max wins). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 22
#define MAGIC 0x46454331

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

static void features(const unsigned char *xi, const float *mu, const float *sd, double *z) {
    double v[D], P[32];
    for (int i = 0; i < D; i++) v[i] = ((double)xi[i] - 127.5) / 31.875;
    double m = 0.0;
    for (int i = 0; i < D; i++) m += v[i];
    m /= D;
    double m2a = 0.0, m2b = 0.0;
    for (int i = 0; i < 32; i++) { m2a += v[i]; m2b += v[32 + i]; }
    double var = 0.0;
    for (int i = 0; i < D; i++) var += (v[i] - m) * (v[i] - m);
    double f0 = m;
    double f1 = m2b / 32.0 - m2a / 32.0;
    double f2 = sqrt(var / D);
    double f3 = 0.0, f4 = 0.0;
    for (int i = 0; i + 1 < D; i++) {
        double d = v[i + 1] - v[i];
        double a = fabs(d);
        if (a > f3) f3 = a;
        f4 += a;
    }
    f4 /= D - 1;
    double d2m = 0.0, f5 = 0.0;
    double d2[D - 2];
    for (int i = 0; i + 2 < D; i++) { d2[i] = v[i + 2] - 2.0 * v[i + 1] + v[i]; d2m += d2[i]; }
    d2m /= D - 2;
    double d2v = 0.0;
    for (int i = 0; i + 2 < D; i++) {
        double a = fabs(d2[i]);
        if (a > f5) f5 = a;
        d2v += (d2[i] - d2m) * (d2[i] - d2m);
    }
    double f6 = f5, f7 = sqrt(d2v / (D - 2));
    double f8 = 0.0;
    for (int i = 1; i + 1 < D; i++) {
        double a = fabs(v[i] - (v[i - 1] + v[i + 1]) / 2.0);
        if (a > f8) f8 = a;
    }
    double noise = 0.0, pmax = 0.0;
    int pk = 0;
    for (int k = 1; k <= 32; k++) {
        double c = 0.0, s = 0.0;
        for (int i = 0; i < D; i++) {
            double a = 2.0 * M_PI * k * i / D;
            c += v[i] * cos(a);
            s += v[i] * sin(a);
        }
        P[k - 1] = c * c + s * s;
        if (P[k - 1] > pmax) { pmax = P[k - 1]; pk = k - 1; }
        if (k >= 16) noise += P[k - 1];
    }
    noise = noise / 17.0 + 1e-12;
    double f9 = pmax / noise, f10 = (double)pk;
    double feat[NF] = {f0, f1, f2, f3, f4, f6, f7, f8, f9, f10};
    for (int k = 0; k < 12; k++) feat[10 + k] = log1p(P[k] / noise);
    for (int j = 0; j < NF; j++) z[j] = (feat[j] - (double)mu[j]) / (double)sd[j];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw != 16 + 4L * (NF * 2 + NF * 2 + NF * 2 + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    int32_t hd[4];
    memcpy(hd, wb, 16);
    if (hd[0] != MAGIC || hd[1] != D || hd[2] != NF || hd[3] != 2) { fprintf(stderr, "bad weights\n"); return 3; }
    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + NF;
    const float *W = sd + NF;      /* W[j*2+c] */
    const float *b = W + NF * 2;   /* b[c] */
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double z[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, mu, sd, z);
        double sc[2];
        for (int c = 0; c < 2; c++) {
            double s = (double)b[c];
            for (int j = 0; j < NF; j++) s += z[j] * (double)W[j * 2 + c];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < 2; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(wb); free(x);
    return 0;
}
```