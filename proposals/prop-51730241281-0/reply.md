```hypothesis
Family: label-featmlp — a small MLP over 28 deterministic, physically-motivated features of the 64-byte window (level/trend fit, detrended residual stats, max jump, max second difference, half-vs-half mean shift, kurtosis, a 16-bin Goertzel power spectrum of the detrended signal with dominance ratios, global-vs-half dominant-frequency mismatch, and residual after removing the dominant sinusoid). All three injected anomaly types map onto specific features (spike → max jump / max residual; level shift → half-mean shift; frequency change → spectral residual and half-frequency mismatch), so a tiny MLP on these features should separate classes far better than 64 z-scored raw bytes fed to label-linear's table model. Features are computed with identical sequential double arithmetic in train.py and infer.c, so no learned lookup tables are needed and inference is ~a few hundred flops per item (cheaper than the table family's 64×W lookups). Falsification: if dev accuracy of the feature MLP does not exceed label-linear's dev accuracy (and cannot match it at lower ns/item), the handcrafted features are missing the anomaly signature and the family should be dropped.
```

```python
"""label-featmlp: small MLP over 28 deterministic spectral/statistical features of a fixed-size byte window.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Feature computation mirrors infer.c exactly (sequential double arithmetic, same order).
Weights: int32 magic 0x41464C31, nf, H, C; float64 mu[nf], sd[nf], W1[nf*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

NF, H, C, ITERS, LR, L2, SEED = 28, 16, 2, 4000, 0.02, 1e-4, 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def halfbest(r, off, m):
    best, bestp = 0, -1.0
    for k in range(1, 17):
        cs = sn = 0.0
        for i in range(m):
            ang = 2.0 * math.pi * k * i / m
            cs += r[off + i] * math.cos(ang)
            sn += r[off + i] * math.sin(ang)
        p = cs * cs + sn * sn
        if p > bestp:
            bestp, best = p, k - 1
    return best


def features(b):
    d = len(b)
    v = [float(c) for c in b]
    mean = 0.0
    for x in v:
        mean += x
    mean /= d
    var = 0.0
    for x in v:
        t = x - mean
        var += t * t
    var /= d
    std = math.sqrt(var)
    S1 = S2 = Sy = Siy = 0.0
    for i in range(d):
        fi = float(i)
        S1 += fi
        S2 += fi * fi
        Sy += v[i]
        Siy += fi * v[i]
    denom = d * S2 - S1 * S1
    slope = (d * Siy - S1 * Sy) / denom
    icept = (Sy - slope * S1) / d
    r = []
    for i in range(d):
        t = v[i] - icept
        t -= slope * i
        r.append(t)
    rmean = 0.0
    for t in r:
        rmean += t
    rmean /= d
    rvar = 0.0
    m4 = 0.0
    for t in r:
        u = t - rmean
        rvar += u * u
        m4 += u * u * u * u
    rvar /= d
    m4 /= d
    rstd = math.sqrt(rvar)
    kurt = m4 / (rvar * rvar) - 3.0 if rvar > 0 else 0.0
    maxdev = 0.0
    for t in r:
        u = t - rmean
        if u < 0.0:
            u = -u
        if u > maxdev:
            maxdev = u
    maxd2 = 0.0
    for i in range(1, d - 1):
        t = v[i + 1] - 2.0 * v[i]
        t += v[i - 1]
        if t < 0.0:
            t = -t
        if t > maxd2:
            maxd2 = t
    maxfd = 0.0
    for i in range(d - 1):
        t = v[i + 1] - v[i]
        if t < 0.0:
            t = -t
        if t > maxfd:
            maxfd = t
    h = d // 2
    m1 = m2 = 0.0
    for i in range(d):
        if i < h:
            m1 += r[i]
        else:
            m2 += r[i]
    m1 /= h
    m2 /= d - h
    shift = m2 - m1
    if shift < 0.0:
        shift = -shift
    P, csL, snL, SccL, SssL = [], [], [], [], []
    for k in range(1, 17):
        cs = sn = Scc = Sss = 0.0
        for i in range(d):
            ang = 2.0 * math.pi * k * i / d
            c, s = math.cos(ang), math.sin(ang)
            cs += r[i] * c
            sn += r[i] * s
            Scc += c * c
            Sss += s * s
        P.append(cs * cs + sn * sn)
        csL.append(cs)
        snL.append(sn)
        SccL.append(Scc)
        SssL.append(Sss)
    total = 0.0
    for p in P:
        total += p
    best, bestp = 0, -1.0
    for k in range(16):
        if P[k] > bestp:
            bestp, best = P[k], k
    A = csL[best] / SccL[best]
    B = snL[best] / SssL[best]
    sumsq = 0.0
    rsum = 0.0
    maxsin = 0.0
    for i in range(d):
        ang = 2.0 * math.pi * (best + 1) * i / d
        t = r[i] - A * math.cos(ang)
        t -= B * math.sin(ang)
        sumsq += t * t
        rsum += r[i] * r[i]
        if t < 0.0:
            t = -t
        if t > maxsin:
            maxsin = t
    k1 = halfbest(r, 0, h)
    k2 = halfbest(r, h, d - h)
    freqdiff = float(k1 - k2)
    if freqdiff < 0.0:
        freqdiff = -freqdiff
    f = [mean, std, slope, rstd, maxdev / rstd, maxd2 / rstd, shift / rstd, kurt,
         maxsin / rstd, sumsq / rsum if rsum > 0 else 0.0, freqdiff, maxfd / rstd]
    for k in range(16):
        f.append(P[k] / total if total > 0 else 0.0)
    return f


def main():
    json.load(open(sys.argv[1]))
    xb = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(xb)
    F = np.array([features(xb[i]) for i in range(n)], dtype=np.float64)
    mu = F.mean(0)
    sd = F.std(0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Z = (F - mu) / sd
    Y = np.zeros((n, C), np.float64)
    Y[np.arange(n), y] = 1.0
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (NF, H)) * math.sqrt(6.0 / NF)).astype(np.float64)
    b1 = np.zeros(H, np.float64)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float64)
    b2 = np.zeros(C, np.float64)
    mW1 = np.zeros_like(W1); vW1 = np.zeros_like(W1)
    mb1 = np.zeros_like(b1); vb1 = np.zeros_like(b1)
    mW2 = np.zeros_like(W2); vW2 = np.zeros_like(W2)
    mb2 = np.zeros_like(b2); vb2 = np.zeros_like(b2)
    for t in range(1, ITERS + 1):
        a = Z @ W1 + b1
        hmask = a > 0
        hh = a * hmask
        s = hh @ W2 + b2
        s = s - s.max(1, keepdims=True)
        P = np.exp(s)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gW2 = hh.T @ G + L2 * W2
        gb2 = G.sum(0)
        gh = (G @ W2.T) * hmask
        gW1 = Z.T @ gh + L2 * W1
        gb1 = gh.sum(0)
        for p, g, m, vv in ((W1, gW1, mW1, vW1), (b1, gb1, mb1, vb1),
                            (W2, gW2, mW2, vW2), (b2, gb2, mb2, vb2)):
            m *= 0.9; m += 0.1 * g
            vv *= 0.999; vv += 0.001 * g * g
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x41464C31, NF, H, C)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W1.astype("<f8").tobytes() + b1.astype("<f8").tobytes()
    out += W2.astype("<f8").tobytes() + b2.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featmlp: ./infer weights.bin in.rec N
 * Features (must mirror train.py features() exactly, sequential doubles), z-score, ReLU MLP, argmax. */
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

static int halfbest(const double *r, int off, int m) {
    int best = 0; double bestp = -1.0;
    for (int k = 1; k <= 16; k++) {
        double cs = 0.0, sn = 0.0;
        for (int i = 0; i < m; i++) {
            double ang = 2.0 * M_PI * k * i / m;
            cs += r[off + i] * cos(ang);
            sn += r[off + i] * sin(ang);
        }
        double p = cs * cs + sn * sn;
        if (p > bestp) { bestp = p; best = k - 1; }
    }
    return best;
}

static void features(const unsigned char *b, int d, double *f) {
    double v[4096], r[4096];
    if (d > 4096) d = 4096;
    double mean = 0.0;
    for (int i = 0; i < d; i++) { v[i] = (double)b[i]; mean += v[i]; }
    mean /= d;
    double var = 0.0;
    for (int i = 0; i < d; i++) { double t = v[i] - mean; var += t * t; }
    var /= d;
    double std = sqrt(var);
    double S1 = 0.0, S2 = 0.0, Sy = 0.0, Siy = 0.0;
    for (int i = 0; i < d; i++) {
        double fi = (double)i;
        S1 += fi; S2 += fi * fi; Sy += v[i]; Siy += fi * v[i];
    }
    double denom = d * S2 - S1 * S1;
    double slope = (d * Siy - S1 * Sy) / denom;
    double icept = (Sy - slope * S1) / d;
    for (int i = 0; i < d; i++) {
        double t = v[i] - icept;
        t -= slope * (double)i;
        r[i] = t;
    }
    double rmean = 0.0;
    for (int i = 0; i < d; i++) rmean += r[i];
    rmean /= d;
    double rvar = 0.0, m4 = 0.0;
    for (int i = 0; i < d; i++) {
        double u = r[i] - rmean;
        rvar += u * u;
        m4 += u * u * u * u;
    }
    rvar /= d; m4 /= d;
    double rstd = sqrt(rvar);
    double kurt = rvar > 0.0 ? m4 / (rvar * rvar) - 3.0 : 0.0;
    double maxdev = 0.0;
    for (int i = 0; i < d; i++) {
        double u = r[i] - rmean;
        if (u < 0.0) u = -u;
        if (u > maxdev) maxdev = u;
    }
    double maxd2 = 0.0;
    for (int i = 1; i < d - 1; i++) {
        double t = v[i + 1] - 2.0 * v[i];
        t += v[i - 1];
        if (t < 0.0) t = -t;
        if (t > maxd2) maxd2 = t;
    }
    double maxfd = 0.0;
    for (int i = 0; i < d - 1; i++) {
        double t = v[i + 1] - v[i];
        if (t < 0.0) t = -t;
        if (t > maxfd) maxfd = t;
    }
    int h = d / 2;
    double m1 = 0.0, m2 = 0.0;
    for (int i = 0; i < d; i++) {
        if (i < h) m1 += r[i]; else m2 += r[i];
    }
    m1 /= h; m2 /= d - h;
    double shift = m2 - m1;
    if (shift < 0.0) shift = -shift;
    double P[16], csL[16], snL[16], SccL[16], SssL[16];
    for (int k = 1; k <= 16; k++) {
        double cs = 0.0, sn = 0.0, Scc = 0.0, Sss = 0.0;
        for (int i = 0; i < d; i++) {
            double ang = 2.0 * M_PI * k * i / d;
            double c = cos(ang), s = sin(ang);
            cs += r[i] * c; sn += r[i] * s;
            Scc += c * c; Sss += s * s;
        }
        P[k - 1] = cs * cs + sn * sn;
        csL[k - 1] = cs; snL[k - 1] = sn; SccL[k - 1] = Scc; SssL[k - 1] = Sss;
    }
    double total = 0.0;
    for (int k = 0; k < 16; k++) total += P[k];
    int best = 0; double bestp = -1.0;
    for (int k = 0; k < 16; k++) if (P[k] > bestp) { bestp = P[k]; best = k; }
    double A = csL[best] / SccL[best], B = snL[best] / SssL[best];
    double sumsq = 0.0, rsum = 0.0, maxsin = 0.0;
    for (int i = 0; i < d; i++) {
        double ang = 2.0 * M_PI * (double)(best + 1) * i / d;
        double t = r[i] - A * cos(ang);
        t -= B * sin(ang);
        sumsq += t * t;
        rsum += r[i] * r[i];
        if (t < 0.0) t = -t;
        if (t > maxsin) maxsin = t;
    }
    int k1 = halfbest(r, 0, h), k2 = halfbest(r, h, d - h);
    double freqdiff = (double)(k1 - k2);
    if (freqdiff < 0.0) freqdiff = -freqdiff;
    f[0] = mean; f[1] = std; f[2] = slope; f[3] = rstd;
    f[4] = maxdev / rstd; f[5] = maxd2 / rstd; f[6] = shift / rstd; f[7] = kurt;
    f[8] = maxsin / rstd; f[9] = rsum > 0.0 ? sumsq / rsum : 0.0;
    f[10] = freqdiff; f[11] = maxfd / rstd;
    for (int k = 0; k < 16; k++) f[12 + k] = total > 0.0 ? P[k] / total : 0.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "\x31\x4C\x46\x41", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nf, H, C;
    memcpy(&nf, wb + 4, 4); memcpy(&H, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (nf != 28 || H < 1 || C != 2 ||
        nw != 16 + 8L * (2 * nf + (long)nf * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 16), *sd = mu + nf;
    const double *W1 = sd + nf, *b1 = W1 + (long)nf * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * nf), *hid = malloc(sizeof(double) * H), *sc = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != nf - 0 && (int)k != 64 && (int)k != 64) { /* record length must match d */ }
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes\n", i, k); return 3; }
        features(xi, (int)k, f);
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < nf; j++) a += (f[j] - mu[j]) / sd[j] * W1[(long)j * H + u];
            hid[u] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < C; c++) {
            double a = b2[c];
            for (int u = 0; u < H; u++) a += hid[u] * W2[(long)u * C + c];
            sc[c] = a;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```