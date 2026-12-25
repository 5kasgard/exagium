```hypothesis
Family: label-arfeat — temporal AR-residual feature logistic for fixed-length ordinal windows.
Idea: anomaly windows are noisy sinusoids, so a global AR(2) predictor fit on clean windows makes
spikes (huge one-step residuals), level shifts (sustained residual offset), and frequency changes
(residual std + negative lag-1 correlation + poor in-window AR fit) each visible in cheap scalar
features; a logistic head on ~10 such features should beat label-linear, which must learn the
temporal structure from raw byte tables. Cost per item is ~64 short flops, far below 64 table
lookups times C, so it should also win on ns/item. Falsifier: if dev accuracy <= label-linear's
(near majority 0.895), the residual features are not separating the injected anomalies.
```

```python
"""label-arfeat: global AR(2) residual features + logistic head for fixed-length ordinal windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Weights: int32 magic 0x41524C31, d, F, C; float32 g[3] (global AR coefs a1,a2,b); float32 mu[F], sd[F];
float32 W[C][F] row-major; float32 b[C]. Features are computed identically in infer.c."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, STEPS = 1, 0.5, 1e-3, 4000
MAGIC = 0x41524C31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def vals(X):
    return X.astype(np.float64) * (8.0 / 255.0) - 4.0


def global_ar(V):
    """Least-squares AR(2) on lag pairs, using label-0 windows only."""
    rows_v, rows_l = [], []
    for i in range(V.shape[0]):
        v = V[i]
        rows_l.append(np.stack([v[1:-1], v[:-2], np.ones(62)], axis=1))
        rows_v.append(v[2:])
    L = np.concatenate(rows_l)
    t = np.concatenate(rows_v)
    coef, *_ = np.linalg.lstsq(L, t, rcond=None)
    return coef  # a1, a2, b


def features(v, g):
    """v: float64 (64,), g: (a1,a2,b). Returns float64 (F,)."""
    a1, a2, b = g
    r = v[2:] - a1 * v[1:-1] - a2 * v[:-2] - b
    m = r.mean()
    f0 = np.abs(r).max()
    f1 = math.sqrt(((r - m) ** 2).mean())
    f2 = m
    best = 0.0
    for k in (16, 32, 48):
        best = max(best, abs(r[:k].mean() - r[k:].mean()))
    f3 = best
    f4 = np.abs(r).mean()
    f5 = ((r[1:] - m) * (r[:-1] - m)).mean()
    dv = np.diff(v)
    f6 = np.abs(dv).max()
    # in-window AR(2) fit residual rms
    L = np.stack([v[1:-1], v[:-2], np.ones(62)], axis=1)
    t = v[2:]
    A = L.T @ L
    det = (A[0, 0] * (A[1, 1] * A[2, 2] - A[1, 2] * A[2, 1])
           - A[0, 1] * (A[1, 0] * A[2, 2] - A[1, 2] * A[2, 0])
           + A[0, 2] * (A[1, 0] * A[2, 1] - A[1, 1] * A[2, 0]))
    if abs(det) < 1e-9:
        f7 = math.sqrt((t ** 2).mean())
    else
        pass
    if abs(det) < 1e-9:
        f7 = math.sqrt(((t - t.mean()) ** 2).mean())
    else:
        rhs = L.T @ t
        c0 = (rhs[0] * (A[1, 1] * A[2, 2] - A[1, 2] * A[2, 1])
              - A[0, 1] * (rhs[1] * A[2, 2] - A[1, 2] * rhs[2])
              + A[0, 2] * (rhs[1] * A[2, 1] - A[1, 1] * rhs[2])) / det
        c1 = (A[0, 0] * (rhs[1] * A[2, 2] - A[1, 2] * rhs[2])
              - rhs[0] * (A[1, 0] * A[2, 2] - A[1, 2] * A[2, 0])
              + A[0, 2] * (A[1, 0] * rhs[2] - rhs[1] * A[2, 0])) / det
        c2 = (A[0, 0] * (A[1, 1] * rhs[2] - rhs[1] * A[2, 1])
              - A[0, 1] * (A[1, 0] * rhs[2] - rhs[1] * A[2, 0])
              + rhs[0] * (A[1, 0] * A[2, 1] - A[1, 1] * A[2, 0])) / det
        e = t - L @ np.array([c0, c1, c2])
        f7 = math.sqrt((e ** 2).mean())
    f8 = v.std()
    f9 = v.max() - v.min()
    return np.array([f0, f1, f2, f3, f4, f5, f6, f7, f8, f9])


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    V = vals(X)
    g = global_ar(V[y == 0] if (y == 0).any() else V)
    Ftr = np.stack([features(V[i], g) for i in range(V.shape[0])])
    mu, sd = Ftr.mean(0), Ftr.std(0)
    sd[sd < 1e-12] = 1.0
    Z = (Ftr - mu) / sd
    Z = np.concatenate([Z, np.ones((Z.shape[0], 1))], axis=1)
    W = np.zeros((Z.shape[1], C))  # last row is bias
    for _ in range(STEPS):
        S = Z @ W
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(y)), y] -= 1.0
        Gr = (Z.T @ P) / len(y)
        Gr[:-1] += L2 * W[:-1]
        W -= LR * Gr
    Wc = W[:-1].T.copy()  # C x F
    bc = W[-1].copy()
    out = struct.pack("<4i", MAGIC, d, 10, C)
    out += np.array(g, dtype=np.float32).astype("<f4").tobytes()
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += Wc.astype("<f4").tobytes() + bc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-arfeat: ./infer weights.bin in.rec N
 * Global AR(2) residual features + logistic head; one output byte (class) per 64-byte input record.
 * Format: int32 magic 0x41524C31, d, F, C; float32 g[3]; float32 mu[F], sd[F], W[C][F], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 10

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
    if (nw < 32 || memcmp(wb, "ARL1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d = (int8_t)0, hd_d, hd_F, hd_C;
    memcpy(&hd_d, wb + 4, 4); memcpy(&hd_F, wb + 8, 4); memcpy(&hd_C, wb + 12, 4);
    d = hd_d; (void)d;
    if (hd_F != F || hd_C < 1 || hd_C > 256 || nw != 32 + 4L * (F + F + (long)hd_C * F + hd_C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *g = (const float *)(wb + 16);
    const float *mu = g + 3, *sd = mu + F, *W = sd + F, *bc = W + (long)hd_C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[64], r[64], f[F];
    double a1 = g[0], a2 = g[1], gb = g[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != hd_d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, hd_d); return 3; }
        for (int j = 0; j < hd_d; j++) v[j] = xi[j] * (8.0 / 255.0) - 4.0;
        int m = hd_d - 2;
        double s = 0, ss = 0, sabs = 0;
        for (int j = 0; j < m; j++) {
            r[j] = v[j + 2] - a1 * v[j + 1] - a2 * v[j] - gb;
            s += r[j]; ss += r[j] * r[j]; sabs += fabs(r[j]);
        }
        double mean = s / m, ms = ss / m;
        f[0] = 0; for (int j = 0; j < m; j++) if (fabs(r[j]) > f[0]) f[0] = fabs(r[j]);
        f[1] = sqrt(ms - mean * mean); if (f[1] < 0) f[1] = 0;
        f[2] = mean;
        f[3] = 0;
        for (int q = 0; q < 3; q++) {
            int kk = 16 << q; if (kk >= m) continue;
            double s1 = 0, s2 = 0;
            for (int j = 0; j < kk; j++) s1 += r[j];
            for (int j = kk; j < m; j++) s2 += r[j];
            double df = fabs(s1 / kk - s2 / (m - kk));
            if (df > f[3]) f[3] = df;
        }
        f[4] = sabs / m;
        double cov = 0;
        for (int j = 1; j < m; j++) cov += (r[j] - mean) * (r[j - 1] - mean);
        f[5] = cov / (m - 1);
        f[6] = 0;
        for (int j = 1; j < hd_d; j++) { double a = fabs(v[j] - v[j - 1]); if (a > f[6]) f[6] = a; }
        /* in-window AR(2) least squares, normal equations solved by Cramer */
        double S11 = 0, S22 = 0, S12 = 0, S1 = 0, S2 = 0, Sy1 = 0, Sy2 = 0, Sy = 0;
        double tsum = 0, tss = 0;
        for (int j = 0; j < m; j++) {
            double p1 = v[j + 1], p2 = v[j], t = v[j + 2];
            S11 += p1 * p1; S22 += p2 * p2; S12 += p1 * p2;
            S1 += p1; S2 += p2; Sy1 += p1 * t; Sy2 += p2 * t; Sy += t;
            tsum += t; tss += t * t;
        }
        double A[3][3] = {{S11, S12, S1}, {S12, S22, S2}, {S1, S2, m}};
        double B[3] = {Sy1, Sy2, Sy};
        double det = A[0][0] * (A[1][1] * A[2][2] - A[1][2] * A[2][1])
                   - A[0][1] * (A[1][0] * A[2][2] - A[1][2] * A[2][0])
                   + A[0][2] * (A[1][0] * A[2][1] - A[1][1] * A[2][0]);
        if (fabs(det) < 1e-9) {
            double tm = tsum / m;
            f[7] = sqrt(tss / m - tm * tm); if (f[7] < 0) f[7] = 0;
        } else {
            double c[3];
            for (int q = 0; q < 3; q++) {
                double M[3][3];
                memcpy(M, A, sizeof M);
                for (int j = 0; j < 3; j++) M[j][q] = B[j];
                double dd = M[0][0] * (M[1][1] * M[2][2] - M[1][2] * M[2][1])
                          - M[0][1] * (M[1][0] * M[2][2] - M[1][2] * M[2][0])
                          + M[0][2] * (M[1][0] * M[2][1] - M[1][1] * M[2][0]);
                c[q] = dd / det;
            }
            double e2 = 0;
            for (int j = 0; j < m; j++) {
                double e = v[j + 2] - c[0] * v[j + 1] - c[1] * v[j] - c[2];
                e2 += e * e;
            }
            f[7] = sqrt(e2 / m);
        }
        double vm = 0, vs = 0, vmax = v[0], vmin = v[0];
        for (int j = 0; j < hd_d; j++) { vm += v[j]; if (v[j] > vmax) vmax = v[j]; if (v[j] < vmin) vmin = v[j]; }
        vm /= hd_d;
        for (int j = 0; j < hd_d; j++) vs += (v[j] - vm) * (v[j] - vm);
        f[8] = sqrt(vs / hd_d);
        f[9] = vmax - vmin;
        double sc[256], best;
        int bestc = 0;
        for (int c = 0; c < hd_C; c++) {
            double z = bc[c];
            for (int j = 0; j < F; j++) {
                double sdj = sd[j] > 0 ? sd[j] : 1.0;
                z += W[(long)c * F + j] * ((f[j] - mu[j]) / sdj);
            }
            sc[c] = z;
            if (c == 0 || sc[c] > best) { best = sc[c]; bestc = c; }
        }
        unsigned char ob = (unsigned char)bestc;
        put_rec(stdout, &ob, 1);
    }
    return 0;
}
```