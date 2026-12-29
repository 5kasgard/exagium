```hypothesis
Family: stat-spec-mlp — a two-stage model that first maps each 64-byte window to ~30 handcrafted
statistical/spectral features computed in closed form, then classifies with a small ReLU MLP.
Features: mean, std, skew, kurtosis, max/std of first differences, half-window mean and std gaps
(level shift), max deviation from a rolling 5-sample median (spike), lag-1 autocorrelation, and
periodogram energies at 12 fixed frequencies plus 8 first-half/second-half energy differences
(frequency change). Each of the three injected anomaly types has a dedicated, near-sufficient
statistic, so a tiny MLP on these features should match or beat raw-table families at a fraction
of the inference cost (one pass of cheap double arithmetic, no per-byte table of 256*d rows).
Cos/sin tables are baked into the weights file so infer.c needs no trig at run time and train/infer
agree exactly. Failure signature: if dev accuracy stays below label-linear (~0.96) or the
spectral split features add nothing, the features are not capturing frequency changes and the
family should be dropped.
```

```python
"""stat-spec-mlp: handcrafted statistics + periodogram features -> small ReLU MLP for the
anomaly task. Deterministic (seed 1), numpy only, single process.
Usage: python3 -s -P train.py card.json train.in train.key weights.bin
Weights format: int32 magic 0x41464C31, F, H, C;
  double mu[F], sd[F];                       (standardisation)
  double CT[KF*D], ST[KF*D];                 (cos/sin, full window, k=1..12)
  double CH[KH*32], SH[KH*32];               (cos/sin, half window, k=1..8)
  float W1[F*H], b1[H], W2[H*C], b2[C].
"""
import json, math, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, EPOCHS = 1, 16, 3e-3, 1e-4, 64, 80
D, KF, KH = 64, 12, 8
MAGIC = 0x41464C31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def tables():
    tt = np.arange(D, dtype=np.float64)
    ks = np.arange(1, KF + 1, dtype=np.float64)
    ang = 2.0 * np.pi * np.outer(ks, tt) / D          # (KF, D)
    CT, ST = np.cos(ang), np.sin(ang)
    th = np.arange(32, dtype=np.float64)
    kh = np.arange(1, KH + 1, dtype=np.float64)
    ang2 = 2.0 * np.pi * np.outer(kh, th) / 32.0      # (KH, 32)
    CH, SH = np.cos(ang2), np.sin(ang2)
    return CT, ST, CH, SH


def features(X, CT, ST, CH, SH):
    """X: (n, D) uint8 -> (n, F) float64, order fixed and mirrored in infer.c."""
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    mean = x.mean(axis=1)
    xm = x - mean[:, None]
    var = (xm * xm).mean(axis=1)
    std = np.sqrt(var) + 1e-12
    f = [mean, std,
         (xm ** 3).mean(axis=1) / std ** 3,
         (xm ** 4).mean(axis=1) / (var * var) - 3.0]
    d = np.diff(x, axis=1)
    f += [np.abs(d).max(axis=1), d.std(axis=1)]
    f += [x[:, 32:].mean(axis=1) - x[:, :32].mean(axis=1),
          x[:, :32].std(axis=1) - x[:, 32:].std(axis=1)]
    med = np.median(np.stack([x[:, t - 2:t + 3] for t in range(2, 62)], axis=1), axis=2)
    f += [np.abs(x[:, 2:62] - med).max(axis=1)]
    f += [((x[:, 1:] * x[:, :-1]).mean(axis=1) - mean * mean) / var]
    for k in range(KF):                                # full-window periodogram
        A = xm @ CT[k]; B = xm @ ST[k]
        f += [(A * A + B * B) / D]
    for k in range(KH):                                # half-window energy difference
        A1 = x[:, :32] @ CH[k]; B1 = x[:, :32] @ SH[k]
        A2 = x[:, 32:] @ CH[k]; B2 = x[:, 32:] @ SH[k]
        P1 = (A1 * A1 + B1 * B1) / 32.0
        P2 = (A2 * A2 + B2 * B2) / 32.0
        f += [(P1 - P2) / var]
    return np.stack(f, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    CT, ST, CH, SH = tables()
    F = X.shape[1] and (10 + KF + KH)
    F = 10 + KF + KH
    Zraw = features(X, CT, ST, CH, SH)
    mu, sd = Zraw.mean(axis=0), Zraw.std(axis=0) + 1e-12
    Z = np.clip((Zraw - mu) / sd, -8.0, 8.0).astype(np.float32)
    n, Fd = Z.shape
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (Fd, H)) * math.sqrt(6.0 / Fd)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0.0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0.0).astype(np.float32)
            grads = [z.T @ gh + L2 * W1, gh.sum(axis=0),
                     h.T @ g + L2 * W2, g.sum(axis=0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, F, H, C)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += CT.astype("<f8").tobytes() + ST.astype("<f8").tobytes()
    out += CH.astype("<f8").tobytes() + SH.astype("<f8").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* stat-spec-mlp inference: ./infer weights.bin in.rec N
 * Recomputes the same 30 features as train.py (using cos/sin tables stored in the weights),
 * standardises, applies the ReLU MLP, writes one class byte per record. C11, libc+libm only. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D  64
#define KF 12
#define KH 8
#define NF (10 + KF + KH)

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

static double median5(double *a) {
    for (int i = 1; i < 5; i++) {
        double v = a[i]; int j = i - 1;
        while (j >= 0 && a[j] > v) { a[j + 1] = a[j]; j--; }
        a[j + 1] = v;
    }
    return a[2];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F, H, C;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&H, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != 0x41464C31 || F != NF || H < 1 || C != 2) { fprintf(stderr, "bad weights\n"); return 3; }
    long tab_bytes = 8L * (2 * F + 2 * KF * D + 2 * KH * 32);
    long mlp_bytes = 4L * ((long)F * H + H + (long)H * C + C);
    if (nw != 16 + tab_bytes + mlp_bytes) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 16);
    const double *sd = mu + F;
    const double *CT = sd + F, *ST = CT + KF * D, *CH = ST + KF * D, *SH = CH + KH * 32;
    const float *W1 = (const float *)((const unsigned char *)SH + KH * 32 * 8);
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double xb[D], f[NF], med[5];
    float acc[H > 0 ? H : 1], sc[8];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *r = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        for (int j = 0; j < D; j++) xb[j] = r[j] * (8.0 / 255.0) - 4.0;
        double mean = 0.0;
        for (int j = 0; j < D; j++) mean += xb[j];
        mean /= D;
        double var = 0.0, m3 = 0.0, m4 = 0.0;
        for (int j = 0; j < D; j++) {
            double v = xb[j] - mean;
            var += v * v; m3 += v * v * v; m4 += v * v * v * v;
        }
        var /= D; m3 /= D * (var + 1e-12) * sqrt(var + 1e-12);
        m4 = m4 / D / ((var + 1e-12) * (var + 1e-12)) - 3.0;
        double std = sqrt(var) + 1e-12;
        double mxd = 0.0, sdd = 0.0, sdd2 = 0.0, ac = 0.0;
        for (int j = 0; j < D - 1; j++) {
            double v = xb[j + 1] - xb[j];
            if (fabs(v) > mxd) mxd = fabs(v);
            sdd += v * v;
            ac += xb[j] * xb[j + 1];
        }
        sdd = sqrt(sdd / (D - 1));
        ac = (ac / (D - 1) - mean * mean) / var;
        double m1 = 0.0, m2 = 0.0, v1 = 0.0, v2 = 0.0;
        for (int j = 0; j < 32; j++) { m1 += xb[j]; m2 += xb[32 + j]; }
        m1 /= 32.0; m2 /= 32.0;
        for (int j = 0; j < 32; j++) { v1 += (xb[j] - m1) * (xb[j] - m1); v2 += (xb[32 + j] - m2) * (xb[32 + j] - m2); }
        v1 = sqrt(v1 / 32.0); v2 = sqrt(v2 / 32.0);
        double sp = 0.0;
        for (int t = 2; t < 62; t++) {
            for (int q = 0; q < 5; q++) med[q] = xb[t - 2 + q];
            double e = fabs(xb[t] - median5(med));
            if (e > sp) sp = e;
        }
        int fi = 0;
        f[fi++] = mean; f[fi++] = std; f[fi++] = m3; f[fi++] = m4;
        f[fi++] = mxd; f[fi++] = sdd;
        f[fi++] = m2 - m1; f[fi++] = v1 - v2;
        f[fi++] = sp; f[fi++] = ac;
        for (int kk = 0; kk < KF; kk++) {
            const double *ct = CT + kk * D, *st = ST + kk * D;
            double A = 0.0, B = 0.0;
            for (int j = 0; j < D; j++) { double v = xb[j] - mean; A += v * ct[j]; B += v * st[j]; }
            f[fi++] = (A * A + B * B) / D;
        }
        for (int kk = 0; kk < KH; kk++) {
            const double *ct = CH + kk * 32, *st = SH + kk * 32;
            double A1 = 0, B1 = 0, A2 = 0, B2 = 0;
            for (int j = 0; j < 32; j++) {
                A1 += xb[j] * ct[j];      B1 += xb[j] * st[j];
                A2 += xb[32 + j] * ct[j]; B2 += xb[32 + j] * st[j];
            }
            double P1 = (A1 * A1 + B1 * B1) / 32.0, P2 = (A2 * A2 + B2 * B2) / 32.0;
            f[fi++] = (P1 - P2) / var;
        }
        for (int j = 0; j < NF; j++) {
            double z = (f[j] - mu[j]) / sd[j];
            if (z > 8.0) z = 8.0; else if (z < -8.0) z = -8.0;
            f[j] = z;
        }
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            const float *w = W1 + (long)u;
            for (int j = 0; j < NF; j++) a += f[j] * w[(long)j * H];
            acc[u] = a > 0.0 ? (float)a : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            double s = b2[c];
            for (int u = 0; u < H; u++) s += acc[u] * W2[(long)u * C + c];
            sc[c] = (float)s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```