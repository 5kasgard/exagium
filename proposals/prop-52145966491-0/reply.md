```hypothesis
Family: featres — hand-crafted temporal anomaly features + weighted L2 logistic regression.
Why: the three anomaly types (spike, level shift, frequency change) are each captured directly by a
small feature set: abs first/second differences and max-abs (spikes), half/quarter mean deltas and
clipped-MA(5) residuals (level shifts), and local sin/cos projections of the full and half windows
(frequency changes). A linear model on ~363 such features is far more expressive than raw-byte
linear (label-linear) for these shapes, yet inference is one 363-dot-product pass, so cost stays
near a few thousand instructions per item. Class weighting handles the 10/90 imbalance.
Failure signature: if dev accuracy <= ~0.96 (label-linear level) at similar cost, the engineered
features are not separating the injected anomalies and the family should be dropped.
```

```python
"""featres: hand-crafted anomaly features + L2-regularized class-weighted logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features (in fixed order, from the 64 recovered samples v = x*8/255 - 4):
 v (64); d1 (63); d2 (62); |d1| (63); [max|d1|, max|d2|, mean, std, min, max, mean|d1|, sign crossings] (8);
 clipped-MA(5) residual r (64); [max|r|, rms r] (2); [m1, m2, m2-m1, q0..q3, q3-q0, max|qi-qj|] (9);
 cos/sin projections k=1..6 full window (12); cos/sin projections k=1..4 each half (16). Total 363.
Weights: int32 magic 0x414E4631, d=64, F, C; float64 mean[F], float64 sd[F]; float32 W[F][C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x414E4631
SEED, LR, L2, BATCH, EPOCHS = 1, 0.05, 1e-3, 128, 200


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = X.astype(np.float64)
    v = X * (8.0 / 255.0) - 4.0
    n = X.shape[0]
    t = np.arange(64.0)
    t2 = np.arange(32.0)
    M = np.zeros((64, 64))
    for i in range(64):
        lo, hi = max(0, i - 2), min(64, i + 3)
        M[i, lo:hi] = 1.0 / (hi - lo)
    d1 = np.diff(v, axis=1)
    d2 = np.diff(v, 2, axis=1)
    s = np.sign(d1)
    cr = ((s[:, :-1] != s[:, 1:]) & (s[:, :-1] != 0) & (s[:, 1:] != 0)).sum(1).astype(np.float64)
    q = np.stack([v[:, i * 16:(i + 1) * 16].mean(1) for i in range(4)], 1)
    cols = [
        v,
        d1,
        d2,
        np.abs(d1),
        np.stack([np.abs(d1).max(1), np.abs(d2).max(1), v.mean(1), v.std(1),
                  v.min(1), v.max(1), np.abs(d1).mean(1), cr], 1),
    ]
    r = v - v @ M.T
    cols += [r, np.stack([np.abs(r).max(1), np.sqrt((r * r).mean(1))], 1)]
    m1 = v[:, :32].mean(1)
    m2 = v[:, 32:].mean(1)
    qmax = np.abs(q[:, :, None] - q[:, None, :]).reshape(n, -1).max(1)
    cols.append(np.stack([m1, m2, m2 - m1, q[:, 0], q[:, 1], q[:, 2], q[:, 3],
                          q[:, 3] - q[:, 0], qmax], 1))
    Fk = []
    for k in range(1, 7):
        Fk += [(v * np.cos(2 * np.pi * k * t / 64)).sum(1),
               (v * np.sin(2 * np.pi * k * t / 64)).sum(1)]
    for k in range(1, 5):
        w1, w2 = np.cos(2 * np.pi * k * t2 / 32), np.sin(2 * np.pi * k * t2 / 32)
        Fk += [(v[:, :32] * w1).sum(1), (v[:, :32] * w2).sum(1),
               (v[:, 32:] * w1).sum(1), (v[:, 32:] * w2).sum(1)]
    cols.append(np.stack(Fk, 1))
    return np.hstack(cols)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Fm = feats(X)
    mean = Fm.mean(0)
    sd = Fm.std(0)
    sd[sd == 0] = 1.0
    Z = (Fm - mean) / sd
    n, F = Z.shape
    npos = max(int((y == 1).sum()), 1)
    nneg = max(int((y == 0).sum()), 1)
    w = np.where(y == 1, n / (2.0 * npos), n / (2.0 * nneg))
    sw = (w / w.mean()).astype(np.float64)
    rng = np.random.default_rng(SEED)
    Wt = np.zeros((F, C))
    b = np.zeros(C)
    mW, vW = np.zeros_like(Wt), np.zeros_like(Wt)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    Y = np.eye(C)[y]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy, ww = Z[idx], Y[idx], sw[idx]
            S = z @ Wt + b
            S = S - S.max(1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(1, keepdims=True)
            G = (P - yy) * ww[:, None] / len(idx)
            gW = z.T @ G + L2 * Wt
            gb = G.sum(0)
            t += 1
            for p, g, m, vv in ((Wt, gW, mW, vW), (b, gb, mb, vb)):
                m *= 0.9
                m += 0.1 * g
                vv *= 0.999
                vv += 0.001 * g * g
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, d, F, C)
    out += mean.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += Wt.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* featres: ./infer weights.bin in.rec N — 363 hand-crafted features + linear classifier.
 * Weights: int32 magic 0x414E4631, d(=64), F(=363), C; float64 mean[F], sd[F]; float32 W[F][C], b[C].
 * Output record is one byte: the argmax class (first max wins). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define NF 363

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

static double sgn(double x) { return x > 0 ? 1.0 : (x < 0 ? -1.0 : 0.0); }

static void features(const unsigned char *x, double *f) {
    double v[64], d1[63], d2[62], r[64];
    int i, k;
    for (i = 0; i < 64; i++) v[i] = x[i] * (8.0 / 255.0) - 4.0;
    double maxd1 = 0, maxd2 = 0, sab = 0;
    for (i = 0; i < 63; i++) {
        d1[i] = v[i + 1] - v[i];
        double ad = fabs(d1[i]);
        if (ad > maxd1) maxd1 = ad;
        sab += ad;
    }
    for (i = 0; i < 62; i++) {
        d2[i] = v[i + 2] - 2 * v[i + 1] + v[i];
        double ad = fabs(d2[i]);
        if (ad > maxd2) maxd2 = ad;
    }
    double sum = 0, sumsq = 0, mn = v[0], mx = v[0];
    for (i = 0; i < 64; i++) {
        sum += v[i]; sumsq += v[i] * v[i];
        if (v[i] < mn) mn = v[i];
        if (v[i] > mx) mx = v[i];
    }
    double mu = sum / 64, sd = sqrt(sumsq / 64 - mu * mu);
    int cr = 0;
    double prev = sgn(d1[0]);
    for (i = 1; i < 63; i++) {
        double s = sgn(d1[i]);
        if (s != 0 && prev != 0 && s != prev) cr++;
        if (s != 0) prev = s;
    }
    double maxr = 0, ssr = 0;
    for (i = 0; i < 64; i++) {
        int lo = i >= 2 ? i - 2 : 0, hi = i <= 61 ? i + 3 : 64;
        double s2 = 0;
        for (k = lo; k < hi; k++) s2 += v[k];
        r[i] = v[i] - s2 / (hi - lo);
        double ar = fabs(r[i]);
        if (ar > maxr) maxr = ar;
        ssr += r[i] * r[i];
    }
    double rms = sqrt(ssr / 64);
    double m1 = 0, m2 = 0, q[4];
    for (i = 0; i < 32; i++) { m1 += v[i]; m2 += v[i + 32]; }
    m1 /= 32; m2 /= 32;
    for (k = 0; k < 4; k++) {
        double s2 = 0;
        for (i = 0; i < 16; i++) s2 += v[k * 16 + i];
        q[k] = s2 / 16;
    }
    double qmax = 0;
    for (k = 0; k < 4; k++)
        for (i = 0; i < 4; i++) {
            double dd = fabs(q[k] - q[i]);
            if (dd > qmax) qmax = dd;
        }
    double *p = f;
    for (i = 0; i < 64; i++) *p++ = v[i];
    for (i = 0; i < 63; i++) *p++ = d1[i];
    for (i = 0; i < 62; i++) *p++ = d2[i];
    for (i = 0; i < 63; i++) *p++ = fabs(d1[i]);
    *p++ = maxd1; *p++ = maxd2; *p++ = mu; *p++ = sd;
    *p++ = mn; *p++ = mx; *p++ = sab / 63; *p++ = (double)cr;
    for (i = 0; i < 64; i++) *p++ = r[i];
    *p++ = maxr; *p++ = rms;
    *p++ = m1; *p++ = m2; *p++ = m2 - m1;
    for (k = 0; k < 4; k++) *p++ = q[k];
    *p++ = q[3] - q[0]; *p++ = qmax;
    for (k = 1; k <= 6; k++) {
        double cs = 0, sn = 0;
        for (i = 0; i < 64; i++) {
            double a = 2 * M_PI * k * i / 64;
            cs += v[i] * cos(a); sn += v[i] * sin(a);
        }
        *p++ = cs; *p++ = sn;
    }
    for (k = 1; k <= 4; k++) {
        double c1 = 0, s1 = 0, c2 = 0, s2 = 0;
        for (i = 0; i < 32; i++) {
            double a = 2 * M_PI * k * i / 32;
            c1 += v[i] * cos(a); s1 += v[i] * sin(a);
            c2 += v[i + 32] * cos(a); s2 += v[i + 32] * sin(a);
        }
        *p++ = c1; *p++ = s1; *p++ = c2; *p++ = s2;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, F, C;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != 0x414E4631 || d != 64 || F != NF || C != 2 ||
        nw != 16L + 16L * F + 4L * F * C + 4L * C) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mean = (const double *)(wb + 16);
    const double *sd = mean + F;
    const float *W = (const float *)(sd + F);
    const float *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * NF);
    double s[2];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, f);
        for (int c = 0; c < C; c++) {
            double acc = b[c];
            for (int j = 0; j < NF; j++)
                acc += W[(long)j * C + c] * ((f[j] - mean[j]) / sd[j]);
            s[c] = acc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```