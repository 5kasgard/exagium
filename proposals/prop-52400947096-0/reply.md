```hypothesis
Family: label-resfeat — a hand-crafted "robust residual statistics" model. Each 64-byte window is decoded back to floats, then reduced to ~18 physical features designed for exactly the three injected anomaly types: point spike (max |1st/2nd difference|), level shift (first-half vs second-half mean), and frequency change (Fourier amplitudes at k=1..6 plus residual statistics after removing the k=1..3 sinusoid components, plus spectral-ratio logs). A small L2-regularized logistic regression on standardized features is trained in numpy and exported as float32 weights; infer.c recomputes the identical double-precision features. Why it should win: the anomalies are large, structured, low-dimensional departures from a smooth sinusoid, so feature engineering should separate them far better than a per-byte linear table, while costing ~64*small ops per item (much cheaper than a 64x256 table lookup net). A result showing it fails: dev accuracy at or below label-linear, indicating the injected anomalies are not captured by point-difference / level-shift / spectral residual statistics.
```

```python
"""label-resfeat: robust residual-feature logistic regression for 64-sample anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features (computed identically in infer.c, doubles): window mean/std; max|d1|, std(d1); max|d2|, std(d2);
half-mean difference; Fourier amplitudes k=1..6; residual std / mean|.| / max|.| after removing k=1..3;
log(amp3/amp1), log(amp4/amp1). Standardized, then L2 logistic regression (Adam, full batch).
Weights: int32 magic 0x52464231, F, then float32 mu[F], inv_sd[F], w[F], b."""
import json, math, struct, sys

import numpy as np

MAGIC, N, SEED, EPOCHS, LR, L2 = 0x52464231, 64, 1, 400, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = v[:, 1:] - v[:, :-1]
    d2 = v[:, 2:] - 2.0 * v[:, 1:-1] + v[:, :-2]
    t = np.arange(N, dtype=np.float64)
    F = [v.mean(1), v.std(1),
         np.abs(d1).max(1), d1.std(1),
         np.abs(d2).max(1), d2.std(1),
         v[:, :32].mean(1) - v[:, 32:].mean(1)]
    amps, proj = [], []
    for k in range(1, 7):
        c = np.cos(2.0 * math.pi * k * t / N)
        s = np.sin(2.0 * math.pi * k * t / N)
        a, b = v @ c, v @ s
        amps.append(np.hypot(a, b) / N)
        proj.append((a, b, c, s))
    F.extend(amps)
    r = v.copy()
    for k in range(1, 4):
        a, b, c, s = proj[k - 1]
        r -= (2.0 / N) * (a[:, None] * c[None, :] + b[:, None] * s[None, :])
    F.extend([r.std(1), np.abs(r).mean(1), np.abs(r).max(1),
              np.log((amps[2] + 1e-9) / (amps[0] + 1e-9)),
              np.log((amps[3] + 1e-9) / (amps[0] + 1e-9))])
    return np.stack(F, axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, N)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    Fd = features(X)
    mu = Fd.mean(0)
    sd = Fd.std(0)
    inv = np.where(sd > 1e-12, 1.0 / np.where(sd > 1e-12, sd, 1.0), 1.0)
    Z = (Fd - mu) * inv
    n, F = Z.shape
    w = np.zeros(F)
    b = 0.0
    mw = np.zeros(F); vw = np.zeros(F); mb = 0.0; vb = 0.0
    for t in range(1, EPOCHS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = (p - y) / n
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<2i", MAGIC, F)
    out += mu.astype("<f4").tobytes() + inv.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resfeat: ./infer weights.bin in.rec N
 * Recomputes the same residual features as train.py (doubles), standardizes, logistic score, class = score>0.
 * Weights: int32 magic 0x52464231, F, float32 mu[F], inv_sd[F], w[F], b. Output record: one byte, the class. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NN 64
#define MAGIC 0x52464231

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static void next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len, const unsigned char **r) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; *r = buf + *pos + 4; *pos += 4 + k;
}

static double mean64(const double *v, int m) {
    double s = 0.0;
    for (int i = 0; i < m; i++) s += v[i];
    return s / m;
}
static double std64(const double *v, int m, double mu) {
    double s = 0.0;
    for (int i = 0; i < m; i++) { double d = v[i] - mu; s += d * d; }
    return sqrt(s / m);
}

static void feat(const unsigned char *x, const double *cs, const double *sn, double *F) {
    double v[NN], d1[NN - 1], d2[NN - 2], r[NN];
    for (int i = 0; i < NN; i++) v[i] = x[i] * (8.0 / 255.0) - 4.0;
    for (int i = 0; i < NN - 1; i++) d1[i] = v[i + 1] - v[i];
    for (int i = 0; i < NN - 2; i++) d2[i] = v[i + 2] - 2.0 * v[i + 1] + v[i];
    double m0 = mean64(v, NN);
    F[0] = m0;
    F[1] = std64(v, NN, m0);
    double mx = 0.0;
    for (int i = 0; i < NN - 1; i++) if (fabs(d1[i]) > mx) mx = fabs(d1[i]);
    F[2] = mx;
    F[3] = std64(d1, NN - 1, mean64(d1, NN - 1));
    mx = 0.0;
    for (int i = 0; i < NN - 2; i++) if (fabs(d2[i]) > mx) mx = fabs(d2[i]);
    F[4] = mx;
    F[5] = std64(d2, NN - 2, mean64(d2, NN - 2));
    double a = 0.0;
    for (int i = 0; i < 32; i++) a += v[i];
    double b = 0.0;
    for (int i = 32; i < NN; i++) b += v[i];
    F[6] = a / 32.0 - b / 32.0;
    double amp[6];
    for (int k = 1; k <= 6; k++) {
        double sa = 0.0, sb = 0.0;
        for (int i = 0; i < NN; i++) { sa += v[i] * cs[k * NN + i]; sb += v[i] * sn[k * NN + i]; }
        amp[k - 1] = sqrt(sa * sa + sb * sb) / NN;
        F[6 + k] = amp[k - 1];
    }
    for (int i = 0; i < NN; i++) r[i] = v[i];
    for (int k = 1; k <= 3; k++) {
        double sa = 0.0, sb = 0.0;
        for (int i = 0; i < NN; i++) { sa += v[i] * cs[k * NN + i]; sb += v[i] * sn[k * NN + i]; }
        for (int i = 0; i < NN; i++)
            r[i] -= (2.0 / NN) * (sa * cs[k * NN + i] + sb * sn[k * NN + i]);
    }
    double rm = mean64(r, NN);
    F[13] = std64(r, NN, rm);
    double s = 0.0; mx = 0.0;
    for (int i = 0; i < NN; i++) { s += fabs(r[i]); if (fabs(r[i]) > mx) mx = fabs(r[i]); }
    F[14] = s / NN;
    F[15] = mx;
    F[16] = log((amp[2] + 1e-9) / (amp[0] + 1e-9));
    F[17] = log((amp[3] + 1e-9) / (amp[0] + 1e-9));
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != (MAGIC & 255) || wb[1] != (MAGIC >> 8 & 255) ||
        wb[2] != (MAGIC >> 16 & 255) || wb[3] != (MAGIC >> 24 & 255)) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    if (F != 18 || nw != 8 + 4L * (3L * F + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *inv = mu + F, *w = inv + F;
    float bf; memcpy(&bf, w + F, 4);
    double cs[7 * NN], sn[7 * NN];
    for (int k = 0; k <= 6; k++)
        for (int i = 0; i < NN; i++) {
            double th = 2.0 * M_PI * k * i / NN;
            cs[k * NN + i] = cos(th); sn[k * NN + i] = sin(th);
        }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double Fv[18];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi;
        next_rec(x, nx, &pos, &k, &xi);
        if ((int)k != NN) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, NN); return 3; }
        feat(xi, cs, sn, Fv);
        double z = bf;
        for (int j = 0; j < F; j++) z += (double)w[j] * ((Fv[j] - (double)mu[j]) * (double)inv[j]);
        unsigned char cls = z > 0.0 ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&cls, 1, 1, stdout);
    }
    return 0;
}
```