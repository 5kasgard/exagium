```hypothesis
Family: label-anofeat — a fixed feature extractor that mimics how anomalies are injected (spike → max |second difference| and max residual from a least-squares line; level shift → mean(half2)−mean(half1) and mean(last8)−mean(first8); frequency change → first/second-difference energy and residual std), followed by a deterministic, seed-free class-weighted logistic regression trained full-batch in numpy.
Why it should do well: label-linear must learn time-shifted difference filters from raw byte tables with ~10% positives; these 13 features put the three anomaly mechanisms almost on the decision boundary axis, so a linear head on them should beat the raw-byte linear table at a tiny CPU cost (13 features vs 64 table lookups × 2 classes).
Result that would show it does not: dev accuracy at or below label-linear, or a large train−dev gap indicating the handcrafted features miss the actual generator (e.g. anomalies not caught by difference/residual statistics).
Determinism: no RNG anywhere (zeros init, full-batch Adam), so reproduce gives byte-identical weights.
```

```python
"""label-anofeat: handcrafted anomaly features + class-weighted logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Weights: int32 magic 0x314F4E41, D (feature count), C (classes);
float32 mu[D], inv_sd[D], W[D*C], b[C].  Features defined identically in infer.c."""
import json, struct, sys

import numpy as np

D = 13
LR, L2, STEPS = 0.1, 1e-3, 4000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(V):
    # V: (n,64) float64 decoded sample values. Must match infer.c exactly.
    n, L = V.shape
    F = np.empty((n, D), dtype=np.float64)
    t = np.arange(L, dtype=np.float64)
    tc = t - t.mean()
    denom = (tc * tc).sum()
    half = L // 2
    e8 = L - 8
    for i in range(n):
        v = V[i]
        m = v.mean()
        s = v.std()
        d1 = np.diff(v)
        d2 = np.diff(d1)
        b = ((v - m) * tc).sum() / denom
        resid = v - (m + b * tc)
        F[i, 0] = m
        F[i, 1] = s
        F[i, 2] = v.max() - v.min()
        F[i, 3] = np.abs(d1).mean()
        F[i, 4] = np.abs(d1).max()
        F[i, 5] = np.abs(d2).mean()
        F[i, 6] = np.abs(d2).max()
        F[i, 7] = np.abs(resid).max()
        F[i, 8] = resid.std()
        F[i, 9] = abs(v[half:].mean() - v[:half].mean())
        F[i, 10] = abs(v[e8:].mean() - v[:8].mean())
        F[i, 11] = b
        F[i, 12] = np.abs(v - m).max() / (s if s > 1e-12 else 1e-12)
    return F


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    V = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    F = features(V)
    mu = F.mean(0)
    sd = F.std(0)
    inv = np.where(sd > 1e-12, 1.0 / np.maximum(sd, 1e-12), 0.0)
    Z = ((F - mu) * inv).astype(np.float64)
    n = len(y)
    p = max((y == 1).mean(), 1e-6)
    wpos = (1.0 - p) / p
    sw = np.where(y == 1, wpos, 1.0)
    sw /= sw.sum()
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((D, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, STEPS + 1):
        S = Z @ W + b
        S = S - S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        g = (P - Y) * sw[:, None]
        gW = Z.T @ g / n + L2 * W
        gb = g.sum(0) / n
        for prm, gr, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            prm -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", 0x314F4E41, D, C)
    out += mu.astype("<f4").tobytes()
    out += inv.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Features (identical to train.py) + linear logistic head. Output: one byte per record, argmax class (first max wins).
 * Weights: int32 magic 0x314F4E41, D, C; float32 mu[D], inv_sd[D], W[D*C], b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D_FEAT 13

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static double v_abs(double x) { return x < 0 ? -x : x; }

static void feat64(const unsigned char *xb, double *F) {
    double v[64], d1[63], d2[62], tc[64];
    double sum = 0.0, sum2 = 0.0;
    int L = 64;
    for (int i = 0; i < L; i++) {
        v[i] = (double)xb[i] / 255.0 * 8.0 - 4.0;
        sum += v[i]; sum2 += v[i] * v[i];
        tc[i] = (double)i - (double)(L - 1) / 2.0;
    }
    double mean = sum / L;
    double var = sum2 / L - mean * mean;
    double sd = var > 0.0 ? var : 0.0;
    sd = sd > 0.0 ? 1.0 : 1.0; /* placeholder, sqrt below */
    double ms = var > 0.0 ? var : 0.0;
    /* numeric sqrt via Newton on var (libc libm allowed, but keep simple) */
    double s = ms > 0.0 ? ms : 1.0;
    for (int it = 0; it < 60; it++) { double ns = 0.5 * (s + ms / s); if (ns == s) break; s = ns; }
    sd = ms > 0.0 ? s : 0.0;
    double denom = 0.0;
    for (int i = 0; i < L; i++) denom += tc[i] * tc[i];
    double num = 0.0;
    double mn = v[0], mx = v[0], zmax = 0.0;
    for (int i = 0; i < L; i++) {
        num += (v[i] - mean) * tc[i];
        if (v[i] < mn) mn = v[i];
        if (v[i] > mx) mx = v[i];
        double z = v_abs(v[i] - mean) / (sd > 1e-12 ? sd : 1e-12);
        if (z > zmax) zmax = z;
    }
    double slope = num / denom;
    double rabsmax = 0.0, rsum = 0.0, rsum2 = 0.0;
    for (int i = 0; i < L; i++) {
        double r = v[i] - (mean + slope * tc[i]);
        double a = v_abs(r);
        if (a > rabsmax) rabsmax = a;
        rsum += r; rsum2 += r * r;
    }
    double rmean = rsum / L;
    double rvar = rsum2 / L - rmean * rmean;
    double rstd = rvar > 0.0 ? 0.0 : 0.0;
    double rs = rvar > 0.0 ? rvar : 1.0;
    for (int it = 0; it < 60; it++) { double ns = 0.5 * (rs + rvar / rs); if (ns == rs) break; rs = ns; }
    rstd = rvar > 0.0 ? rs : 0.0;
    double a1 = 0.0, a2 = 0.0, mx1 = 0.0, mx2 = 0.0;
    for (int i = 0; i < L - 1; i++) d1[i] = v[i + 1] - v[i];
    for (int i = 0; i < L - 2; i++) d2[i] = d1[i + 1] - d1[i];
    for (int i = 0; i < L - 1; i++) { double a = v_abs(d1[i]); a1 += a; if (a > mx1) mx1 = a; }
    for (int i = 0; i < L - 2; i++) { double a = v_abs(d2[i]); a2 += a; if (a > mx2) mx2 = a; }
    double sh = 0.0, s1 = 0.0, s8a = 0.0, s8b = 0.0;
    for (int i = 32; i < L; i++) sh += v[i];
    for (int i = 0; i < 32; i++) s1 += v[i];
    for (int i = 56; i < L; i++) s8a += v[i];
    for (int i = 0; i < 8; i++) s8b += v[i];
    F[0] = mean;
    F[1] = sd;
    F[2] = mx - mn;
    F[3] = a1 / (L - 1);
    F[4] = mx1;
    F[5] = a2 / (L - 2);
    F[6] = mx2;
    F[7] = rabsmax;
    F[8] = rstd;
    F[9] = v_abs(sh / 32.0 - s1 / 32.0);
    F[10] = v_abs(s8a / 8.0 - s8b / 8.0);
    F[11] = slope;
    F[12] = zmax;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x41 || wb[1] != 0x4E || wb[2] != 0x4F || wb[3] != 0x31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t hd0, D, C;
    memcpy(&hd0, wb, 4); memcpy(&D, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (hd0 != 0x314F4E41 || D != D_FEAT || C != 2 ||
        nw != 12L + 4L * (D + D + (long)D * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12);
    const float *inv = mu + D;
    const float *W = inv + D;
    const float *b = W + (long)D * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double F[D_FEAT], sc[2];
        feat64(x + pos + 4, F);
        pos += 4 + k;
        for (int c = 0; c < C; c++) sc[c] = b[c];
        for (int j = 0; j < D; j++) {
            double z = (F[j] - (double)mu[j]) * (double)inv[j];
            sc[0] += z * (double)W[(long)j * C];
            sc[1] += z * (double)W[(long)j * C + 1];
        }
        best = sc[1] > sc[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```