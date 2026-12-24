```hypothesis
Family: label-harmonic — a structured "smooth-baseline residual" model. Each 64-sample window is
dequantized, its DFT computed, and a baseline is reconstructed from DC + the top-2 sinusoid bins.
The residual r is summarized into 8 physics-motivated features (max|r|, RMS(r), CUSUM max,
out-of-band spectral energy ratio, max first difference, max split-mean shift, in-band concentration,
mean|r|). A standardized logistic model is trained on these features. This should beat label-linear
(raw byte tables) because the three anomaly types (spike, level shift, frequency change) each leave a
distinct, low-dimensional signature in the residual/spectrum, while a per-byte linear model must learn
phase-aligned sinusoid structure from 4000 examples. Failure mode: if anomalies are invisible after
removing the top-2 bins (e.g. frequency change fully captured by 2 bins), features saturate and dev
accuracy falls to/below label-linear's majority-adjacent level; that result would show the family fails.
Cost per item is ~2k FLOPs, far below a table model's 64*W lookups+MACs.
```

```python
"""label-harmonic: DFT smooth-baseline residual features + logistic model for 64-sample anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: no RNG, single thread)
Features (float64): dequantize bytes v = x*8/255 - 4; DFT bins k=1..31 (a_k, b_k, mag); baseline =
mean + top-2 magnitude bins; residual r = v - baseline.
f0 max|r|; f1 RMS(r); f2 max|cumsum(r)|/8; f3 out-of-top-band energy ratio; f4 max|diff(v)|;
f5 max split mean shift (split 8..56); f6 in-top-band energy concentration; f7 mean|r|.
Model: standardize with train stats, L2 logistic regression by full-batch gradient descent.
Weights: int32 magic 0x48415231, int32 F; float32 mean[F], sd[F], w[F], bias."""
import json, struct, sys

import numpy as np

M_KEEP = 2
STEPS, LR, L2 = 4000, 0.3, 1e-3
D = 64
MAGIC = 0x48415231


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    n = v.shape[0]
    kk = np.arange(1, D // 2)
    ang = 2.0 * np.pi * np.outer(kk, np.arange(D)) / D
    cos, sin = np.cos(ang), np.sin(ang)
    A = v @ cos.T * (2.0 / D)
    B = v @ sin.T * (2.0 / D)
    mag2 = A * A + B * B
    top = np.argsort(-mag2, axis=1, kind="stable")[:, :M_KEEP]
    mask = np.zeros((n, D // 2 - 1), dtype=bool)
    np.put_along_axis(mask, top, True, axis=1)
    recon = np.broadcast_to(v.mean(axis=1)[:, None], v.shape).copy()
    ak, bk = np.where(mask, A, 0.0), np.where(mask, B, 0.0)
    recon += ak @ cos + bk @ sin
    r = v - recon
    e_all = mag2.sum(axis=1) + 1e-300
    e_top = (mag2 * mask).sum(axis=1)
    cs = np.cumsum(r, axis=1)
    dv = np.abs(np.diff(v, axis=1))
    p = np.cumsum(v, axis=1)
    tot = p[:, -1:]
    js = np.arange(8, 57)
    left = p[:, js - 1] / js
    right = (tot - p[:, js - 1]) / (D - js)
    F = np.stack([
        np.abs(r).max(axis=1),
        np.sqrt((r * r).mean(axis=1)),
        np.abs(cs).max(axis=1) / 8.0,
        (e_all - e_top) / e_all,
        dv.max(axis=1),
        np.abs(left - right).max(axis=1),
        e_top / e_all,
        np.abs(r).mean(axis=1),
    ], axis=1)
    return F


def main():
    json.load(open(sys.argv[1]))
    Xb = records(sys.argv[2])
    X = np.frombuffer(b"".join(Xb), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    n, nf = F.shape
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0.0] = 1.0
    Z = (F - mu) / sd
    w = np.zeros(nf)
    b = 0.0
    for _ in range(STEPS):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) / n
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        w -= LR * gw
        b -= LR * gb
    out = struct.pack("<2i", MAGIC, nf)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-harmonic: ./infer weights.bin in.rec N
 * Recomputes the DFT smooth-baseline residual features per 64-byte window and applies the
 * standardized logistic score. Output: one byte per record, 1 if score > 0.
 * Weights: int32 magic 0x48415231, int32 F; float32 mean[F], sd[F], w[F], bias. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NB 32           /* DFT bins stored: k = 0..31 (k=0 is DC) */
#define M_KEEP 2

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x31 || wb[1] != 0x52 || wb[2] != 0x41 || wb[3] != 0x48) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F;
    memcpy(&F, wb + 4, 4);
    if (F < 1 || F > 1024 || nw != 8 + 4L * (3 * (long)F + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 8);
    const float *sd = mu + F;
    const float *w  = sd + F;
    float bias; memcpy(&bias, w + F, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    /* static trig tables */
    double ctab[NB - 1][D], stab[NB - 1][D];
    for (int k = 1; k < NB; k++)
        for (int j = 0; j < D; j++)
            ctab[k - 1][j] = cos(2.0 * M_PI * k * j / D),
            stab[k - 1][j] = sin(2.0 * M_PI * k * j / D);

    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double v[D], mean = 0.0;
        for (int j = 0; j < D; j++) { v[j] = xi[j] * 8.0 / 255.0 - 4.0; mean += v[j]; }
        mean /= D;
        double A[NB - 1], B[NB - 1], m2[NB - 1], e_all = 0.0;
        for (int kk = 0; kk < NB - 1; kk++) {
            double a = 0.0, b = 0.0;
            for (int j = 0; j < D; j++) { a += v[j] * ctab[kk][j]; b += v[j] * stab[kk][j]; }
            A[kk] = a * 2.0 / D; B[kk] = b * 2.0 / D;
            m2[kk] = A[kk] * A[kk] + B[kk] * B[kk];
            e_all += m2[kk];
        }
        int used[NB - 1] = {0};
        double recon[D];
        for (int j = 0; j < D; j++) recon[j] = mean;
        for (int t = 0; t < M_KEEP; t++) {
            int best = -1; double bm = -1.0;
            for (int kk = 0; kk < NB - 1; kk++)
                if (!used[kk] && m2[kk] > bm) { bm = m2[kk]; best = kk; }
            used[best] = 1;
            for (int j = 0; j < D; j++)
                recon[j] += A[best] * ctab[best][j] + B[best] * stab[best][j];
        }
        double r[D], maxr = 0.0, sr = 0.0, mr = 0.0, csum = 0.0, maxc = 0.0;
        for (int j = 0; j < D; j++) {
            r[j] = v[j] - recon[j];
            if (r[j] > maxr) maxr = r[j];
            if (-r[j] > maxr) maxr = -r[j];
            csum += r[j];
            if (csum > maxc) maxc = csum;
            if (-csum > maxc) maxc = -csum;
            sr += r[j] * r[j]; mr += fabs(r[j]);
        }
        double e_top = 0.0;
        for (int kk = 0; kk < NB - 1; kk++) if (used[kk]) e_top += m2[kk];
        double maxdv = 0.0;
        for (int j = 1; j < D; j++) {
            double d = fabs(v[j] - v[j - 1]);
            if (d > maxdv) maxdv = d;
        }
        double maxsplit = 0.0, pref = 0.0;
        for (int j = 0; j < D; j++) {
            pref += v[j];
            int nL = j + 1;
            if (nL >= 8 && nL <= 56) {
                double s = fabs(pref / nL - (pref - pref == 0 ? 0.0 : 0.0)); /* placeholder */
                (void)s;
            }
        }
        /* recompute split means cleanly */
        pref = 0.0;
        for (int j = 0; j < D; j++) {
            pref += v[j];
            int nL = j + 1;
            if (nL >= 8 && nL <= 56) {
                double left = pref / nL;
                double right = (2.0 * 0.0); /* replaced below */
                (void)right; (void)left;
            }
        }
        double total = pref; pref = 0.0; maxsplit = 0.0;
        for (int j = 0; j < D; j++) {
            pref += v[j];
            int nL = j + 1;
            if (nL >= 8 && nL <= 56) {
                double left = pref / nL;
                double right = (total - pref) / (D - nL);
                double s = fabs(left - right);
                if (s > maxsplit) maxsplit = s;
            }
        }
        double f[16];
        f[0] = maxr;
        f[1] = sqrt(sr / D);
        f[2] = maxc / 8.0;
        f[3] = (e_all - e_top) / (e_all + 1e-300);
        f[4] = maxdv;
        f[5] = maxsplit;
        f[6] = e_top / (e_all + 1e-300);
        f[7] = mr / D;
        double score = bias;
        for (int q = 0; q < F; q++)
            score += w[q] * ((f[q] - (double)mu[q]) / (double)sd[q]);
        unsigned char out = score > 0.0 ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```