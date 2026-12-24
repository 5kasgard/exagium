```hypothesis
Family: label-feat — engineered anomaly features (window statistics) + a small ReLU head, exported as a fixed feature vector model for label tasks with fixed-size byte items.
Why: the three anomaly types have direct statistical signatures — a single +-8 sd spike shows in max |x - median| and max second difference; a +6 sd level shift in prefix/suffix mean differences; a frequency change in the Goertzel magnitude spectrum (energy leaking off the dominant bin). A ~18-dim feature vector + ReLU net should separate these far better than a per-byte linear table, which must learn time-aligned byte weights. Fail signal: if dev accuracy does not beat label-linear (or the byte-table baseline), the feature set is missing the discriminative statistic.
Deterministic (seed 1), numpy-only training; infer.c computes the same features in double precision and does one matrix pass per item — cheaper per item than a 64x256 table lookup chain.
```

```python
"""Feature family for label tasks with fixed-size byte items (anomaly windows).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
18 engineered window features (level/statistics/spectrum) are z-scored and fed to a small ReLU net
(H hidden units, H=0 gives logistic regression). Adam, minibatch 64, fixed epochs.
Weights format: int32 magic 0x46454131 ('FEA1'), F, H, C; float32 mu[F], invsd[F]; float32 W1[F][W],
b1[W] (W = H, or C for linear); if H: float32 W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 8
SEED, LR, L2, BATCH, EPOCHS = 1, 0.05, 1e-4, 64, 400
MAGIC = 0x46454131


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    """X: (n,64) uint8 -> (n,18) float64. Must mirror infer.c exactly."""
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = x.shape
    mean = x.mean(axis=1)
    std = x.std(axis=1)
    xs = np.sort(x, axis=1)
    med = 0.5 * (xs[:, d // 2 - 1] + xs[:, d // 2])
    maxdev = np.abs(x - med[:, None]).max(axis=1)
    d1 = np.abs(np.diff(x, axis=1)).max(axis=1)
    d2 = np.abs(x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]).max(axis=1)
    cs = np.cumsum(x, axis=1)
    tot = cs[:, -1]
    sp = []
    for s in (16, 32, 48):
        sp.append(np.abs(cs[:, s - 1] / s - (tot - cs[:, s - 1]) / (d - s)))
    idx = np.arange(8, 57)
    pm = cs[:, 7:56] / idx[None, :]
    sm = (tot[:, None] - cs[:, 7:56]) / (d - idx)[None, :]
    maxsplit = np.abs(pm - sm).max(axis=1)
    dx = x - mean[:, None]
    den = (dx * dx).sum(axis=1) + 1e-9
    ac1 = (dx[:, :-1] * dx[:, 1:]).sum(axis=1) / den
    i = np.arange(d)
    mags = []
    for k in range(1, 7):
        ang = 2.0 * math.pi * k * i / d
        re = (x * np.cos(ang)[None, :]).sum(axis=1)
        im = (x * np.sin(ang)[None, :]).sum(axis=1)
        mags.append(np.hypot(re, im) / (d / 2.0))
    M = np.stack(mags, axis=1)
    P = (M * M).sum(axis=1)
    ratio = (P - (M * M).max(axis=1)) / (P + 1e-12)
    rng = xs[:, -1] - xs[:, 0]
    return np.stack([mean, std, maxdev, d1, d2, sp[0], sp[1], sp[2], maxsplit,
                     ac1, M[0], M[1], M[2], M[3], M[4], M[5], ratio, rng], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X).shape[1]
    Fx = features(X)
    mu = Fx.mean(axis=0)
    sd = Fx.std(axis=0)
    sd[sd < 1e-6] = 1.0
    Z = ((Fx - mu) / sd).astype(np.float64)
    n = len(Z)
    rng = np.random.default_rng(SEED)
    W = H if H else C
    if H:
        W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float64)
        b1 = np.zeros(H)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float64)
        b2 = np.zeros(C)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((F, C))
        b1 = np.zeros(C)
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return P / len(yy)
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = sg(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = sg(z @ W1 + b1)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, F, H, C)
    out += mu.astype("<f4").tobytes() + (1.0 / sd).astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    if H:
        out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Feature family for label tasks: ./infer weights.bin in.rec N
 * Recomputes the 18 window features per 64-byte record (see train.py), z-scores with stored
 * stats, and runs a linear or one-hidden-layer-ReLU head. Output: one byte, the argmax class
 * (first max wins). Format: int32 magic 0x46454131, F, H, C; float32 mu[F], invsd[F],
 * W1[F][W], b1[W]; if H: W2[H][C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 64
#define MAXF 32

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

/* features: 18 values, mirroring train.py features() */
static void compute_features(const unsigned char *xb, int d, double *f) {
    double x[MAXD];
    double PI = 3.14159265358979323846;
    for (int i = 0; i < d; i++) x[i] = (double)xb[i] * (8.0 / 255.0) - 4.0;
    double mean = 0.0;
    for (int i = 0; i < d; i++) mean += x[i];
    mean /= d;
    double var = 0.0;
    for (int i = 0; i < d; i++) var += (x[i] - mean) * (x[i] - mean);
    double std = sqrt(var / d);
    double xs[MAXD];
    memcpy(xs, x, sizeof(double) * d);
    qsort(xs, d, sizeof(double), cmpd);
    double med = 0.5 * (xs[d / 2 - 1] + xs[d / 2]);
    double maxdev = 0.0;
    for (int i = 0; i < d; i++) {
        double v = fabs(x[i] - med);
        if (v > maxdev) maxdev = v;
    }
    double maxd1 = 0.0;
    for (int i = 0; i + 1 < d; i++) {
        double v = fabs(x[i + 1] - x[i]);
        if (v > maxd1) maxd1 = v;
    }
    double maxd2 = 0.0;
    for (int i = 0; i + 2 < d; i++) {
        double v = fabs(x[i + 2] - 2.0 * x[i + 1] + x[i]);
        if (v > maxd2) maxd2 = v;
    }
    double cs[MAXD];
    double acc = 0.0;
    for (int i = 0; i < d; i++) { acc += x[i]; cs[i] = acc; }
    double tot = cs[d - 1];
    int splits[3] = {16, 32, 48};
    for (int s = 0; s < 3; s++) {
        int k = splits[s];
        f[5 + s] = fabs(cs[k - 1] / k - (tot - cs[k - 1]) / (d - k));
    }
    double maxsplit = 0.0;
    for (int k = 8; k <= 56 && k < d; k++) {
        double pm = cs[k - 1] / k;
        double sm = (tot - cs[k - 1]) / (d - k);
        double v = fabs(pm - sm);
        if (v > maxsplit) maxsplit = v;
    }
    double num = 0.0;
    for (int i = 0; i + 1 < d; i++) num += (x[i] - mean) * (x[i + 1] - mean);
    double ac1 = num / (var + 1e-9);
    double M[6], P = 0.0, Mmax = 0.0;
    for (int k = 1; k <= 6; k++) {
        double re = 0.0, im = 0.0;
        for (int i = 0; i < d; i++) {
            double ang = 2.0 * PI * k * i / d;
            re += x[i] * cos(ang);
            im += x[i] * sin(ang);
        }
        M[k - 1] = hypot(re, im) / (d / 2.0);
        P += M[k - 1] * M[k - 1];
        if (M[k - 1] > Mmax) Mmax = M[k - 1];
    }
    double ratio = (P - Mmax * Mmax) / (P + 1e-12);
    double rng = xs[d - 1] - xs[0];
    f[0] = mean; f[1] = std; f[2] = maxdev; f[3] = maxd1; f[4] = maxd2;
    f[8] = maxsplit; f[9] = ac1;
    for (int k = 0; k < 6; k++) f[10 + k] = M[k];
    f[16] = ratio; f[17] = rng;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "FEA1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t F, H, C;
    memcpy(&F, wb + 4, 4); memcpy(&H, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (F < 1 || F > MAXF || C < 1 || C > 256 || H < 0 || H > 4096) { fprintf(stderr, "bad weights\n"); return 3; }
    long W = H ? H : C;
    long need = 16L + 4L * (2L * F + F * W + W + (H ? (long)H * C + C : 0));
    if (nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16);
    const float *invsd = mu + F;
    const float *W1 = invsd + F;
    const float *b1 = W1 + (long)F * W;
    const float *W2 = b1 + W;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[MAXF], z[MAXF];
    float acc[4096], s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != MAXD && (int)k > MAXD) { fprintf(stderr, "item %ld too long\n", i); return 3; }
        if ((int)k <= 2) { fprintf(stderr, "item %ld too short\n", i); return 3; }
        compute_features(xi, (int)k, f);
        for (int j = 0; j < F; j++) z[j] = (f[j] - (double)mu[j]) * (double)invsd[j];
        if (H) {
            for (int u = 0; u < H; u++) {
                double a = (double)b1[u];
                for (int j = 0; j < F; j++) a += z[j] * (double)W1[(long)j * H + u];
                acc[u] = a > 0.0 ? (float)a : 0.0f;
            }
            for (int c = 0; c < C; c++) {
                double v = (double)b2[c];
                for (int u = 0; u < H; u++) v += (double)acc[u] * (double)W2[(long)u * C + c];
                s[c] = (float)v;
            }
        } else {
            for (int c = 0; c < C; c++) {
                double v = (double)b1[c];
                for (int j = 0; j < F; j++) v += z[j] * (double)W1[(long)j * C + c];
                s[c] = (float)v;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```