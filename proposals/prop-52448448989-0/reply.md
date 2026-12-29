```hypothesis
Family "label-feat": hand-engineered signal features + logistic regression, exported as a small linear model.
The anomalies are defined in signal space (single spike, level shift, frequency change on a noisy sinusoid), but
label-linear's per-byte additive table cannot express position-invariant diagnostics like "max residual after
removing the dominant sinusoid" or "power ratio of top-2 FFT bins". I compute 14 scalar features per window
(mean, std, max deviation, max |Δ|, std Δ, max Δ², half-window mean shift, zero crossings, FFT top-1/top-2 power
ratios, dominant frequency, residual std/max after subtracting the dominant sinusoid, kurtosis), standardize them,
and fit a 2-class softmax with full-batch Adam (deterministic, no RNG needed). Spike → huge max-residual /
max-Δ², level shift → half-mean diff and Δ burst, frequency change → FFT ratio and residual features; a linear
readout over these should separate the 10% positives far better than an additive byte table. If dev accuracy does
not beat label-linear (or cost per item is not clearly lower at matched accuracy), the hypothesis fails — e.g. if
the injected anomalies are best detected by position-specific byte patterns that my features discard.
```

```python
"""label-feat: engineered signal features + softmax regression for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, stdlib+numpy, single thread)
Features (per 64-byte window, x = b/255*8 - 4): mean, std, max|x-mean|, max|d1|, std(d1), max|d2|,
half-mean shift, zero-crossing rate, FFT top-1 / top-2 power ratios (k=1..10), dominant frequency,
residual std / max after removing dominant sinusoid, kurtosis. Standardized, full-batch Adam, L2.
Weights: int32 magic 0x46454131, F, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC, LR, STEPS, L2 = 0x46454131, 0.05, 3000, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, L = x.shape
    m = x.mean(1)
    xc = x - m[:, None]
    s = np.sqrt((xc * xc).mean(1))
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    hm = x[:, L // 2:].mean(1) - x[:, :L // 2].mean(1)
    zc = ((xc[:, 1:] * xc[:, :-1]) < 0).sum(1) / float(L - 1)
    idx = np.arange(L)
    RE = np.empty((n, 10)); IM = np.empty((n, 10)); P = np.empty((n, 10))
    for k in range(1, 11):
        ang = 2.0 * np.pi * k * idx / L
        RE[:, k - 1] = x @ np.cos(ang)
        IM[:, k - 1] = x @ np.sin(ang)
        P[:, k - 1] = RE[:, k - 1] ** 2 + IM[:, k - 1] ** 2
    tot = P.sum(1) + 1e-30
    kb = P.argmax(1)
    srt = np.sort(P, axis=1)
    r1 = P[np.arange(n), kb] / tot
    r2 = srt[:, -2] / tot
    angk = 2.0 * np.pi * (kb + 1)[:, None] * idx[None, :] / L
    rec = (2.0 / L) * (RE[np.arange(n), kb][:, None] * np.cos(angk) + IM[np.arange(n), kb][:, None] * np.sin(angk))
    res = xc - rec
    rstd = res.std(1)
    rmax = np.abs(res).max(1)
    kurt = (xc ** 4).mean(1) / np.maximum(s, 1e-9) ** 4
    return np.stack([m, s, np.abs(xc).max(1), np.abs(d1).max(1), d1.std(1), np.abs(d2).max(1),
                     hm, zc, r1, (kb + 1) / 10.0, r2, rstd, rmax, kurt], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Z = (F - mu) / sd
    n, d = Z.shape
    W = np.zeros((d, C)); b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.eye(C)[y]
    for t in range(1, STEPS + 1):
        S = Z @ W + b
        S -= S.max(1, keepdims=True)
        Pm = np.exp(S); Pm /= Pm.sum(1, keepdims=True)
        G = (Pm - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, d, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-feat: ./infer weights.bin in.rec N — engineered features + linear classifier.
 * Weights: int32 magic 0x46454131, F, C; float32 mu[F], sd[F], W[F][C], b[C]. Output: one byte per record. */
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

#define F 14
#define L 64

static void features(const unsigned char *bb, double *f) {
    double x[L], xc[L], d1[L - 1], d2[L - 2], re[10], im[10], pw[10];
    double m = 0, s = 0, hm, zc = 0, tot = 0, r1, r2, rstd = 0, rmax = 0, kurt = 0, m4 = 0;
    int i, k, kb = 0, kb2 = 0;
    for (i = 0; i < L; i++) { x[i] = bb[i] / 255.0 * 8.0 - 4.0; m += x[i]; }
    m /= L;
    for (i = 0; i < L; i++) xc[i] = x[i] - m;
    for (i = 0; i < L; i++) s += xc[i] * xc[i];
    s = sqrt(s / L);
    for (i = 0; i < L - 1; i++) d1[i] = x[i + 1] - x[i];
    for (i = 0; i < L - 2; i++) d2[i] = x[i + 2] - 2.0 * x[i + 1] + x[i];
    hm = 0; for (i = L / 2; i < L; i++) hm += x[i];
    double h1 = 0; for (i = 0; i < L / 2; i++) h1 += x[i];
    hm = hm / (L - L / 2) - h1 / (L / 2);
    for (i = 0; i < L - 1; i++) if (xc[i] * xc[i + 1] < 0) zc += 1.0;
    zc /= (L - 1);
    for (k = 1; k <= 10; k++) {
        double a = 0, b = 0;
        for (i = 0; i < L; i++) {
            double ang = 2.0 * M_PI * k * i / L;
            a += x[i] * cos(ang); b += x[i] * sin(ang);
        }
        re[k - 1] = a; im[k - 1] = b;
        pw[k - 1] = a * a + b * b;
        tot += pw[k - 1];
    }
    tot += 1e-30;
    for (k = 0; k < 10; k++) { if (pw[k] > pw[kb]) { kb2 = kb; kb = k; } else if (pw[k] > pw[kb2]) kb2 = k; }
    r1 = pw[kb] / tot; r2 = pw[kb2] / tot;
    double rs = 0;
    for (i = 0; i < L; i++) {
        double ang = 2.0 * M_PI * (kb + 1) * i / L;
        double res = xc[i] - (2.0 / L) * (re[kb] * cos(ang) + im[kb] * sin(ang));
        rs += res * res;
        if (fabs(res) > rmax) rmax = fabs(res);
    }
    rstd = sqrt(rs / L);
    for (i = 0; i < L; i++) { double t4 = xc[i] * xc[i] * xc[i] * xc[i]; m4 += t4; }
    kurt = m4 / L / (fmax(s, 1e-9) * fmax(s, 1e-9) * fmax(s, 1e-9) * fmax(s, 1e-9));
    double md1 = 0, sd1 = 0, md2 = 0, mx = 0;
    for (i = 0; i < L; i++) if (fabs(xc[i]) > mx) mx = fabs(xc[i]);
    for (i = 0; i < L - 1; i++) { if (fabs(d1[i]) > md1) md1 = fabs(d1[i]); sd1 += d1[i] * d1[i]; }
    sd1 = sqrt(sd1 / (L - 1));
    for (i = 0; i < L - 2; i++) if (fabs(d2[i]) > md2) md2 = fabs(d2[i]);
    f[0] = m; f[1] = s; f[2] = mx; f[3] = md1; f[4] = sd1; f[5] = md2;
    f[6] = hm; f[7] = zc; f[8] = r1; f[9] = (kb + 1) / 10.0; f[10] = r2;
    f[11] = rstd; f[12] = rmax; f[13] = kurt;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x31 || wb[1] != 0x41 || wb[2] != 0x45 || wb[3] != 0x46) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t Fh = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t C = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    if (Fh != F || C != 2 || nw != 12 + 4L * (F + F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[F], sc[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }
        features(xi, f);
        for (int c = 0; c < C; c++) {
            double v = b[c];
            for (int j = 0; j < F; j++) v += W[(long)j * C + c] * ((f[j] - mu[j]) / sd[j]);
            sc[c] = v;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```