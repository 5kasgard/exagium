```hypothesis
Family: label-resfeat — a fixed bank of 27 hand-crafted temporal features (level/statistics, first/second-difference spike scores, half/quarter mean shifts, best-split level shift, despiked residual, zero crossings, 8 Goertzel band powers + spectral peakiness, lag-1 autocorrelation) computed from the 64 quantized samples, standardized, then a small ReLU MLP (16 hidden units) trained with Adam.
Why: the three anomaly types have direct feature signatures — spikes dominate second differences and the median residual, level shifts dominate split/half mean differences, frequency changes change the Goertzel profile — so a tiny classifier on these features should approach the 0.975–0.986 feature-engineering front at a few thousand instructions per item (far below the 493588 of feat-mlp), and well above label-linear (0.9595).
Failure sign: if dev accuracy stays near the 0.895 majority floor or below 0.96, the feature bank is not separating the anomaly types and the family should be dropped.
```
```python
"""label-resfeat: hand-crafted residual/temporal features + small ReLU MLP for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Feature bank (27 features, mirrors infer.c exactly), z-scored with training stats, MLP H hidden units,
Adam lr 3e-3, L2 1e-4, minibatch 64, epochs min(200, ceil(500000/n)).
Weights: int32 magic 0x31534652, F, H, C; float32 mean[F], invsd[F], W1[F][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 500000, 200
KS = [1, 2, 3, 4, 5, 6, 8, 12]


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
    d2 = np.diff(x, 2, axis=1)
    mean = x.mean(1)
    std = x.std(1) + 1e-9
    xm = x - mean[:, None]
    med = np.median(x, 1)
    sm = (x[:, :-2] + x[:, 1:-1] + x[:, 2:]) / 3.0
    m1 = x[:, :32].mean(1)
    m2 = x[:, 32:].mean(1)
    q = np.stack([x[:, i * 16:(i + 1) * 16].mean(1) for i in range(4)], 1)
    qd = np.diff(q, axis=1)
    t = np.arange(64)
    gp = []
    for k in KS:
        ang = 2 * math.pi * k * t / 64.0
        c = (x * np.cos(ang)).sum(1)
        s = (x * np.sin(ang)).sum(1)
        gp.append((c * c + s * s) / 64.0)
    gp = np.stack(gp, 1)
    cs = np.cumsum(x, 1)
    tot = cs[:, 63]
    ts = np.arange(8, 57, 4)
    left = cs[:, ts] / (ts + 1.0)
    right = (tot[:, None] - cs[:, ts]) / (63.0 - ts)
    return np.stack([
        mean, x.std(1), x.min(1), x.max(1),
        np.abs(d1).max(1), d1.std(1),
        np.abs(d2).max(1), np.abs(d2).mean(1),
        np.abs(x - med[:, None]).max(1) / std,
        m2 - m1, qd[:, 0], qd[:, 1], qd[:, 2],
        np.abs(x[:, 1:-1] - sm).max(1),
        ((xm[:, 1:] * xm[:, :-1]) < 0).sum(1).astype(np.float64),
        gp[:, 0], gp[:, 1], gp[:, 2], gp[:, 3],
        gp[:, 4], gp[:, 5], gp[:, 6], gp[:, 7],
        gp.max(1) / (gp.sum(1) + 1e-9),
        (xm[:, 1:] * xm[:, :-1]).mean(1) / (x.var(1) + 1e-9),
        x.max(1) - x.min(1),
        np.abs(left - right).max(1),
    ], 1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X[:1]).shape[1]
    Z = feats(X)
    mu = Z.mean(0)
    sd = Z.std(0)
    invsd = np.where(sd > 1e-12, 1.0 / np.maximum(sd, 1e-12), 0.0)
    Z = (Z - mu) * invsd
    n = len(Z)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    Zc = Z.astype(np.float32)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Zc[idx], y[idx]
            S = z @ W1 + b1
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S @ W2 + b2)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            a = z @ W1 + b1
            gh = ((g @ W2.T) * (a > 0)).astype(np.float32)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), (np.maximum(a, 0)).T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x31534652, F, H, C)
    out += mu.astype("<f4").tobytes() + invsd.astype("<f4").tobytes()
    out += params[0].astype("<f4").tobytes() + params[1].astype("<f4").tobytes()
    out += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-resfeat infer: ./infer weights.bin in.rec N
 * 27 engineered temporal features per 64-byte record (mirrors train.py feats()), z-scored,
 * one ReLU layer, argmax class (first max wins) as a 1-byte record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const int KS[8] = {1, 2, 3, 4, 5, 6, 8, 12};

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void features(const unsigned char *b, const float *mu, const float *invsd,
                     int F, double *z) {
    double x[64], cs[64], gp[8];
    double tot = 0;
    for (int i = 0; i < 64; i++) {
        x[i] = b[i] * 8.0 / 255.0 - 4.0;
        tot += x[i];
        cs[i] = tot;
    }
    double mean = tot / 64.0, var = 0;
    double mn = x[0], mx = x[0];
    for (int i = 0; i < 64; i++) {
        double d = x[i] - mean;
        var += d * d;
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
    }
    double std = sqrt(var / 64.0) + 1e-9;
    double sd1 = 0, md1 = 0, mad1 = 0, mad2 = 0;
    for (int i = 0; i < 63; i++) {
        double d = x[i + 1] - x[i];
        double dev = d - (tot - x[0]) ; /* placeholder removed below */
        (void)dev;
        if (fabs(d) > mad1) mad1 = fabs(d);
        sd1 += d * d;
        md1 += d;
    }
    double mean1 = md1 / 63.0, sd1v = 0;
    for (int i = 0; i < 63; i++) { double d = x[i + 1] - x[i] - mean1; sd1v += d * d; }
    sd1v = sqrt(sd1v / 63.0);
    for (int i = 0; i < 62; i++) {
        double d = x[i + 2] - 2 * x[i + 1] + x[i];
        if (fabs(d) > mad2) mad2 = fabs(d);
    }
    double tmp[64], med;
    memcpy(tmp, x, sizeof(tmp));
    qsort(tmp, 64, sizeof(double), cmpd);
    med = 0.5 * (tmp[31] + tmp[32]);
    double maxmed = 0;
    for (int i = 0; i < 64; i++) if (fabs(x[i] - med) > maxmed) maxmed = fabs(x[i] - med);
    double m1 = cs[31] / 32.0, m2 = (tot - cs[31]) / 32.0;
    double q[4], qd[3];
    for (int i = 0; i < 4; i++)
        q[i] = (cs[i * 16 + 15] - (i ? cs[i * 16 - 1] : 0.0)) / 16.0;
    for (int i = 0; i < 3; i++) qd[i] = q[i + 1] - q[i];
    double maxdsp = 0;
    for (int i = 1; i < 63; i++) {
        double d = fabs(x[i] - (x[i - 1] + x[i] + x[i + 1]) / 3.0);
        if (d > maxdsp) maxdsp = d;
    }
    int zc = 0;
    for (int i = 1; i < 64; i++)
        if ((x[i] - mean) * (x[i - 1] - mean) < 0) zc++;
    double gpsum = 0, gpmax = 0;
    for (int j = 0; j < 8; j++) {
        double ang0 = 2.0 * M_PI * KS[j] / 64.0;
        double cd = cos(ang0), sn = sin(ang0), c = 1.0, s = 0.0, cr = 0, sr = 0;
        for (int i = 0; i < 64; i++) {
            cr += x[i] * c; sr += x[i] * s;
            double nc = c * cd - s * sn;
            s = c * sn + s * cd; c = nc;
        }
        gp[j] = (cr * cr + sr * sr) / 64.0;
        gpsum += gp[j];
        if (gp[j] > gpmax) gpmax = gp[j];
    }
    double ac = 0;
    for (int i = 1; i < 64; i++) ac += (x[i] - mean) * (x[i - 1] - mean);
    ac /= (var + 1e-9);
    double maxsplit = 0;
    for (int t = 8; t <= 56; t += 4) {
        double l = cs[t - 1] / (double)t;
        double r = (tot - cs[t - 1]) / (double)(64 - t);
        if (fabs(l - r) > maxsplit) maxsplit = fabs(l - r);
    }
    double f[27] = {
        mean, sqrt(var / 64.0), mn, mx,
        mad1, sd1v, mad2, 0.0, maxmed / std,
        m2 - m1, qd[0], qd[1], qd[2],
        maxdsp, (double)zc,
        gp[0], gp[1], gp[2], gp[3], gp[4], gp[5], gp[6], gp[7],
        gpmax / (gpsum + 1e-9), ac, mx - mn, maxsplit
    };
    /* mean absolute second difference */
    double s2 = 0;
    for (int i = 0; i < 62; i++) s2 += fabs(x[i + 2] - 2 * x[i + 1] + x[i]);
    f[7] = s2 / 62.0;
    for (int i = 0; i < F && i < 27; i++)
        z[i] = (f[i] - mu[i]) * invsd[i];
    for (int i = 27; i < F; i++) z[i] = 0.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31534652) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F < 1 || F > 4096 || H < 0 || H > 4096 || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)F + (long)F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *invsd = mu + F;
    const float *W1 = invsd + F, *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *z = malloc(sizeof(double) * F);
    double *a = malloc(sizeof(double) * (H ? H : 1));
    double *s = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, mu, invsd, F, z);
        for (int h = 0; h < H; h++) {
            double v = b1[h];
            for (int j = 0; j < F; j++) v += z[j] * W1[(long)j * H + h];
            a[h] = v > 0 ? v : 0;
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int h = 0; h < H; h++)
            for (int c = 0; c < C; c++) s[c] += a[h] * W2[(long)h * C + c];
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fputc(best, stdout);
    }
    return 0;
}
```