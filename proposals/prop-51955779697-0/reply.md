```hypothesis
Family: label-anofeat — a hand-crafted feature extractor for anomaly windows (mean/std per half, first/second differences, lag-1 autocorrelation, Goertzel power at cycles k=1..8, spike z-score, min/max) followed by a balanced logistic regression. The three anomaly types are low-dimensional in this feature space: spikes blow up diff/max-z features, level shifts separate the half means, frequency changes move spectral power between Goertzel bins. A linear model on these features should beat raw-byte linear (label-linear) which must learn the mapping implicitly. If dev accuracy is not above label-linear's (or majority+margin), the feature set does not capture the injected anomaly types and the family fails.
```
```python
"""label-anofeat: hand-crafted anomaly features + balanced logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Weights: int32 magic 0x31464E41, int32 F; float32 mu[F], sd[F], w[F]; float32 b."""
import json, math, struct, sys

import numpy as np

SEED, LR, EPOCHS = 1, 0.05, 400
F = 22
MAGIC = 0x31464E41


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = v.shape[0]
    m = v.mean(1)
    sd = v.std(1)
    d1 = np.abs(np.diff(v, axis=1))
    maxd1 = d1.max(1)
    d2 = np.abs(v[:, 2:] - 2 * v[:, 1:-1] + v[:, :-2])
    meand2 = d2.mean(1)
    meanabs = np.abs(v).mean(1)
    vmin, vmax = v.min(1), v.max(1)
    m1, m2 = v[:, :32].mean(1), v[:, 32:].mean(1)
    s1, s2 = v[:, :32].std(1), v[:, 32:].std(1)
    vc = v - m[:, None]
    den = (vc ** 2).sum(1)
    num = (vc[:, :-1] * vc[:, 1:]).sum(1)
    ac1 = np.where(den > 0, num / np.where(den > 0, den, 1.0), 0.0)
    j = np.arange(64)
    P = []
    for k in range(1, 9):
        ang = 2 * math.pi * k * j / 64.0
        pc = v @ np.cos(ang)
        ps = v @ np.sin(ang)
        P.append((pc ** 2 + ps ** 2) / 64.0)
    P = np.stack(P, 1)
    maxz = np.abs(vc / np.where(sd[:, None] > 0, sd[:, None], 1.0)).max(1)
    psum = P.sum(1)
    pfrac = np.where(psum > 0, P.max(1) / np.where(psum > 0, psum, 1.0), 0.0)
    return np.stack([m, sd, maxd1, meand2, meanabs, vmin, vmax, m1, m2, s1, s2,
                     ac1, P[:, 0], P[:, 1], P[:, 2], P[:, 3], P[:, 4], P[:, 5],
                     P[:, 6], P[:, 7], maxz, pfrac], 1), n


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    A, n = feats(X)
    mu = A.mean(0)
    sd = A.std(0)
    sd[sd < 1e-12] = 1.0
    Z = (A - mu) / sd
    pos = y.sum()
    wpos = (n - pos) / max(pos, 1.0)
    sw = np.where(y > 0.5, wpos, 1.0)
    sw /= sw.mean()
    rng = np.random.default_rng(SEED)
    w = np.zeros(F)
    b = 0.0
    mw = np.zeros(F); vw = np.zeros(F)
    for t in range(1, EPOCHS + 1):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) * sw
        gw = (Z.T @ g) / n + 1e-4 * w
        gb = g.mean()
        mw = 0.9 * mw + 0.1 * gw
        vw = 0.999 * vw + 0.001 * gw * gw
        w -= LR * mw / (1 - 0.9 ** t) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * gb
    out = struct.pack("<2i", MAGIC, F)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes() + w.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anofeat: ./infer weights.bin in.rec N — features + logistic threshold. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 22
#define MAGIC 0x31464E41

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

static double ct[8][64], st[8][64];
static void init_tables(void) {
    for (int k = 1; k <= 8; k++)
        for (int j = 0; j < 64; j++) {
            double a = 2.0 * M_PI * k * j / 64.0;
            ct[k - 1][j] = cos(a); st[k - 1][j] = sin(a);
        }
}

static void features(const unsigned char *xb, double *f) {
    double v[64], m = 0, meanabs = 0, m1 = 0, m2 = 0;
    for (int j = 0; j < 64; j++) { v[j] = xb[j] * (8.0 / 255.0) - 4.0; m += v[j]; meanabs += fabs(v[j]); }
    m /= 64.0; meanabs /= 64.0;
    for (int j = 0; j < 32; j++) { m1 += v[j]; m2 += v[32 + j]; }
    m1 /= 32.0; m2 /= 32.0;
    double var = 0, var1 = 0, var2 = 0, vmin = v[0], vmax = v[0];
    for (int j = 0; j < 64; j++) {
        double d = v[j] - m; var += d * d;
        if (j < 32) { double d1 = v[j] - m1; var1 += d1 * d1; }
        else { double d2 = v[j] - m2; var2 += d2 * d2; }
        if (v[j] < vmin) vmin = v[j];
        if (v[j] > vmax) vmax = v[j];
    }
    double sd = sqrt(var / 64.0), s1 = sqrt(var1 / 32.0), s2 = sqrt(var2 / 32.0);
    double maxd1 = 0, meand2 = 0, num = 0, maxz = 0;
    for (int j = 0; j + 1 < 64; j++) {
        double d = fabs(v[j + 1] - v[j]);
        if (d > maxd1) maxd1 = d;
    }
    for (int j = 1; j + 1 < 64; j++) meand2 += fabs(v[j + 1] - 2 * v[j] + v[j - 1]);
    meand2 /= 62.0;
    for (int j = 0; j + 1 < 64; j++) num += (v[j] - m) * (v[j + 1] - m);
    double ac1 = var > 0 ? num / var : 0.0;
    if (sd > 0) for (int j = 0; j < 64; j++) { double z = fabs(v[j] - m) / sd; if (z > maxz) maxz = z; }
    double P[8], psum = 0, pmax = 0;
    for (int k = 0; k < 8; k++) {
        double pc = 0, ps = 0;
        for (int j = 0; j < 64; j++) { pc += v[j] * ct[k][j]; ps += v[j] * st[k][j]; }
        P[k] = (pc * pc + ps * ps) / 64.0;
        psum += P[k];
        if (P[k] > pmax) pmax = P[k];
    }
    f[0] = m; f[1] = sd; f[2] = maxd1; f[3] = meand2; f[4] = meanabs;
    f[5] = vmin; f[6] = vmax; f[7] = m1; f[8] = m2; f[9] = s1; f[10] = s2;
    f[11] = ac1;
    for (int k = 0; k < 8; k++) f[12 + k] = P[k];
    f[20] = maxz;
    f[21] = psum > 0 ? pmax / psum : 0.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != (MAGIC & 255) || wb[1] != (MAGIC >> 8 & 255) ||
        wb[2] != (MAGIC >> 16 & 255) || wb[3] != (MAGIC >> 24 & 255)) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t f32; memcpy(&f32, wb + 4, 4);
    if (f32 != F || nw != 8 + 12L * F + 4) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + F, *w = sd + F;
    float b; memcpy(&b, wb + 8 + 12L * F, 4);
    init_tables();
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double fv[F];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, fv);
        double s = b;
        for (int j = 0; j < F; j++) s += w[j] * ((fv[j] - mu[j]) / sd[j]);
        unsigned char out = s > 0.0 ? 1 : 0;
        putchar(out);
    }
    fflush(stdout);
    return 0;
}
```