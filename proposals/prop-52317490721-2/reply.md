```hypothesis
Family: label-anofeat — hand-crafted anomaly features (per-window statistics + short-Fourier block
amplitudes) feeding a small L2-regularized logistic model with an accuracy-tuned decision threshold.
The three injected anomaly types are each captured by an explicit, nearly noise-free statistic: a
single +-8 sd spike by robust max |x-median|/MAD and max lag-1 diff; a +6 sd level shift by the
half-window mean difference; a frequency change by variation of 16-sample DFT block amplitudes for
k=1..8. Raw-byte linear/MLP families must learn these implicitly from 4000 examples; the engineered
features make them linearly separable, so accuracy should clearly beat label-linear while inference
stays cheap (no table lookups, ~64 cos/sin + a few passes per item). Decision threshold is tuned only
on the card's tuning split (last 20% of train.in, file order), then training uses all of train.
Falsification: if dev accuracy of this family is <= label-linear's, or if per-item cost is not
lower, the engineered-feature hypothesis fails for this generator.
```

```python
"""label-anofeat: engineered anomaly features + logistic model with tuned threshold.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Features (double): mean, sd, robust spike score, half-window shift, mean/max |diff|,
for k=1..8 the spread of 16-sample DFT block amplitudes, and global DFT amplitude/sd.
Weights file: int32 magic 0x41465431 ('AFT1'), int32 F, then float64 mu[F], sd[F], w[F], b, t.
Decision at inference: class 1 iff standardized score >= t."""
import json, os, struct, sys

for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np

TWO_PI = 6.283185307179586
STEPS, LR, L2 = 2000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = V.shape[0]
    mean = V.mean(1)
    sd = V.std(1)
    srt = np.sort(V, axis=1)
    med = (srt[:, 31] + srt[:, 32]) / 2.0
    dev = np.abs(V - med[:, None])
    ad = np.sort(dev, axis=1)
    mad = (ad[:, 31] + ad[:, 32]) / 2.0
    spike = dev.max(1) / (1.4826 * mad + 1e-6)
    shift = np.abs(V[:, :32].mean(1) - V[:, 32:].mean(1)) / (sd + 1e-6)
    d = np.abs(np.diff(V, axis=1))
    meandiff = d.mean(1)
    maxdiff = d.max(1) / (sd + 1e-6)
    F = [mean, sd, spike, shift, meandiff, maxdiff]
    VB = V.reshape(n, 4, 16)
    for k in range(1, 9):
        ang = TWO_PI * np.array([float(k * j) for j in range(64)]) / 64.0
        ct, st = np.cos(ang), np.sin(ang)
        cs = np.zeros((n, 4)); sn = np.zeros((n, 4))
        for j in range(16):
            cs += VB[:, :, j] * ct[None, :, j]
            sn += VB[:, :, j] * st[None, :, j]
        amp = np.sqrt(cs * cs + sn * sn) / 16.0
        m = amp.mean(1)
        F.append((amp.max(1) - amp.min(1)) / (m + 1e-9))
    cg = np.zeros(n); sg = np.zeros(n)
    ang = TWO_PI * np.arange(64, dtype=np.float64) / 64.0
    ct, st = np.cos(ang), np.sin(ang)
    for j in range(64):
        cg += V[:, j] * ct[j]
        sg += V[:, j] * st[j]
    gamp = np.sqrt(cg * cg + sg * sg) / 64.0
    F.append(gamp / (sd + 1e-6))
    return np.stack(F, axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Z = features(X)
    n, F = Z.shape
    cut = (n * 4) // 5
    mu = Z[:cut].mean(0)
    sd = Z[:cut].std(0)
    sd[sd <= 0] = 1.0
    Zs = (Z - mu) / sd
    w = np.zeros(F); b = 0.0
    npos = max(int((y == 1).sum()), 1); nneg = max(int((y == 0).sum()), 1)
    cw = np.where(y == 1, n / (2.0 * npos), n / (2.0 * nneg))
    m = np.zeros(F); v = np.zeros(F); mb = 0.0; vb = 0.0
    for t in range(1, STEPS + 1):
        s = Zs @ w + b
        p = np.where(s >= 0, 1.0 / (1.0 + np.exp(-s)), np.exp(s) / (1.0 + np.exp(s)))
        r = (p - y) * cw / n
        gw = Zs.T @ r + L2 * w
        gb = r.sum()
        m = 0.9 * m + 0.1 * gw; v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    # threshold tuned on the tuning split (last 20% of train.in, file order)
    st = Zs[cut:] @ w + b
    yt = y[cut:]
    cands = np.unique(st)
    best_t, best_acc = float(cands[0]) - 1.0, float(((st < cands[0]) == (yt == 0)).mean())
    for t in cands:
        acc = float(((st >= t) == (yt == 1)).mean())
        if acc > best_acc:
            best_acc, best_t = acc, float(t)
    out = struct.pack("<2i", 0x41465431, F)
    out += np.concatenate([mu, sd, np.append(w, [b, best_t])]).astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat inference: ./infer weights.bin in.rec N
 * Recomputes the same engineered features as train.py (double precision, same op order),
 * scores with a stored linear model, emits class 1 iff score >= threshold. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TWO_PI 6.283185307179586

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

static int cmp_double(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void features(const unsigned char *x, double *f) {
    double v[64], srt[64], ad[64], amp[4];
    double cg = 0.0, sg = 0.0;
    int i = 0;
    for (int n = 0; n < 64; n++) v[n] = x[n] * (8.0 / 255.0) - 4.0;
    double mean = 0.0;
    for (int n = 0; n < 64; n++) mean += v[n];
    mean /= 64.0;
    double var = 0.0;
    for (int n = 0; n < 64; n++) { double d = v[n] - mean; var += d * d; }
    var /= 64.0;
    double sd = sqrt(var);
    memcpy(srt, v, sizeof srt);
    qsort(srt, 64, sizeof(double), cmp_double);
    double med = (srt[31] + srt[32]) / 2.0;
    double mxdev = 0.0;
    for (int n = 0; n < 64; n++) {
        double d = fabs(v[n] - med);
        ad[n] = d;
        if (d > mxdev) mxdev = d;
    }
    qsort(ad, 64, sizeof(double), cmp_double);
    double mad = (ad[31] + ad[32]) / 2.0;
    f[i++] = mean;
    f[i++] = sd;
    f[i++] = mxdev / (1.4826 * mad + 1e-6);
    double a = 0.0, b2 = 0.0;
    for (int n = 0; n < 32; n++) { a += v[n]; b2 += v[n + 32]; }
    a /= 32.0; b2 /= 32.0;
    f[i++] = fabs(a - b2) / (sd + 1e-6);
    double dsum = 0.0, dmax = 0.0;
    for (int n = 0; n < 63; n++) {
        double d = fabs(v[n + 1] - v[n]);
        dsum += d;
        if (d > dmax) dmax = d;
    }
    f[i++] = dsum / 63.0;
    f[i++] = dmax / (sd + 1e-6);
    for (int k = 1; k <= 8; k++) {
        for (int blk = 0; blk < 4; blk++) {
            double c = 0.0, s = 0.0;
            for (int j = 0; j < 16; j++) {
                int n = blk * 16 + j;
                double ang = TWO_PI * ((double)(k * n)) / 64.0;
                c += v[n] * cos(ang);
                s += v[n] * sin(ang);
            }
            amp[blk] = sqrt(c * c + s * s) / 16.0;
        }
        double m = (amp[0] + amp[1] + amp[2] + amp[3]) / 4.0;
        double mx = amp[0], mn = amp[0];
        for (int blk = 1; blk < 4; blk++) {
            if (amp[blk] > mx) mx = amp[blk];
            if (amp[blk] < mn) mn = amp[blk];
        }
        f[i++] = (mx - mn) / (m + 1e-9);
    }
    for (int n = 0; n < 64; n++) {
        double ang = TWO_PI * ((double)n) / 64.0;
        cg += v[n] * cos(ang);
        sg += v[n] * sin(ang);
    }
    f[i++] = sqrt(cg * cg + sg * sg) / 64.0 / (sd + 1e-6);
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x31 || wb[1] != 0x54 || wb[2] != 0x46 || wb[3] != 0x41) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F;
    memcpy(&F, wb + 4, 4);
    if (F < 1 || F > 1024 || nw != 8 + 8L * (3L * F + 2)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 8);
    const double *sd = mu + F;
    const double *w = sd + F;
    double bias = w[F], thr = w[F + 1];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * F);
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, f);
        double s = bias;
        for (int j = 0; j < F; j++) {
            double d = sd[j] > 0.0 ? sd[j] : 1.0;
            s += w[j] * ((f[j] - mu[j]) / d);
        }
        unsigned char cls = s >= thr ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```