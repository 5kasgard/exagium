```hypothesis
Family: label-anofeat — a hand-crafted feature extractor for anomaly windows (level stats, half-mean shift, first-difference stats, moving-average residuals, least-squares line residuals, and 8 DFT harmonic amplitudes) followed by L2-regularized logistic regression trained by deterministic IRLS in numpy. The three injected anomaly types (spike, level shift, frequency change) each leave a direct signature in these features (residual max, half-mean diff, high-harmonic / leakage energy), so a 17-dim linear model should generalize far better from 4000 noisy windows than a 64×256 byte-table model, while costing ~50 float ops per item at inference. Failure mode: if sinusoid phase/shape makes the raw byte sequence more informative than these summaries (e.g. frequency changes not reflected in harmonic amplitudes), dev accuracy will fall at or below the label-linear baseline; that result would falsify the family.
```

```python
"""label-anofeat: handcrafted anomaly features + L2 logistic regression (IRLS).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, single thread)
Features per 64-byte window (decoded x = b*8/255 - 4): mean, std, second-half minus
first-half mean, mean|first diff|, max|first diff|, std and max of residual from a
5-point moving average, std and max of residual from a least-squares line, and DFT
amplitudes at harmonics k=1..8. Standardized; ridge IRLS, 30 iterations.
weights.bin: int32 magic 0x31464144, int32 d, int32 F; float32 mu[F], inv_sd[F], w[F], b."""
import json, struct, sys

import numpy as np

D = 64
MAGIC = 0x31464144
LAM, ITERS = 1.0, 30


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = X.shape[0]
    F = [v.mean(1), v.std(1), v[:, D // 2:].mean(1) - v[:, :D // 2].mean(1)]
    d1 = np.diff(v, axis=1)
    F.append(np.abs(d1).mean(1))
    F.append(np.abs(d1).max(1))
    pad = np.pad(v, ((0, 0), (2, 2)), mode="edge")
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(pad, axis=1)], axis=1)
    sm = (cs[:, 5:5 + D] - cs[:, 0:D]) / 5.0
    r = v - sm
    F.append(r.std(1))
    F.append(np.abs(r).max(1))
    t0 = np.arange(D, dtype=np.float64) - (D - 1) / 2.0
    slope = (v * t0).sum(1) / (t0 * t0).sum()
    r2 = v - v.mean(1)[:, None] - slope[:, None] * t0
    F.append(r2.std(1))
    F.append(np.abs(r2).max(1))
    ang = 2.0 * np.pi * np.arange(D, dtype=np.float64) / D
    for k in range(1, 9):
        a = (v * np.cos(k * ang)).sum(1)
        b = (v * np.sin(k * ang)).sum(1)
        F.append(np.sqrt(a * a + b * b))
    return np.stack(F, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    A = feats(X)
    mu = A.mean(0)
    sd = A.std(0)
    sd[sd < 1e-12] = 1.0
    Z = np.concatenate([(A - mu) / sd, np.ones((len(A), 1))], axis=1)
    w = np.zeros(Z.shape[1])
    I = np.eye(Z.shape[1])
    I[-1, -1] = 0.0  # do not regularize bias
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w)))
        p = np.clip(p, 1e-9, 1 - 1e-9)
        g = p * (1 - p)
        H = (Z * g[:, None]).T @ Z + LAM * I
        gr = Z.T @ (p - y) + LAM * (I @ w)
        w = w - np.linalg.solve(H, gr)
    b = float(w[-1])
    wf = w[:-1].astype(np.float32)
    out = struct.pack("<2i", MAGIC, D)
    out += mu.astype("<f4").tobytes() + (1.0 / sd).astype("<f4").tobytes()
    out += wf.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat inference: ./infer weights.bin in.rec N
 * Recomputes the 17 handcrafted features per 64-byte window in double precision,
 * z-scores with stored stats, and outputs class 1 iff bias + w.z > 0.
 * Format: int32 magic 0x31464144, int32 d, float32 mu[F], inv_sd[F], w[F], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define F 17
#define MAGIC 0x31464144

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

static double vbuf[D], sm[D], r2[D];

static void featurize(const unsigned char *xb, double *f) {
    for (int i = 0; i < D; i++) vbuf[i] = xb[i] * (8.0 / 255.0) - 4.0;
    double mean = 0, m2 = 0;
    for (int i = 0; i < D; i++) mean += vbuf[i];
    mean /= D;
    for (int i = 0; i < D; i++) { double e = vbuf[i] - mean; m2 += e * e; }
    f[0] = mean; f[1] = sqrt(m2 / D);
    double h1 = 0, h2 = 0;
    for (int i = 0; i < D / 2; i++) h1 += vbuf[i];
    for (int i = D / 2; i < D; i++) h2 += vbuf[i];
    f[2] = h2 / (D / 2) - h1 / (D / 2);
    double ad = 0, mad = 0;
    for (int i = 0; i + 1 < D; i++) { double d = fabs(vbuf[i + 1] - vbuf[i]); ad += d; if (d > mad) mad = d; }
    f[3] = ad / (D - 1); f[4] = mad;
    for (int i = 0; i < D; i++) {
        double s = 0;
        for (int j = i - 2; j <= i + 2; j++) {
            int jj = j < 0 ? 0 : (j >= D ? D - 1 : j);
            s += vbuf[jj];
        }
        sm[i] = s / 5.0;
    }
    double rs = 0, rm = 0;
    for (int i = 0; i < D; i++) { double e = vbuf[i] - sm[i]; rs += e * e; if (fabs(e) > rm) rm = fabs(e); }
    f[5] = sqrt(rs / D); f[6] = rm;
    double t0c = (D - 1) / 2.0, tt = 0, vt = 0;
    for (int i = 0; i < D; i++) { double t0 = i - t0c; tt += t0 * t0; vt += vbuf[i] * t0; }
    double slope = vt / tt, inter = mean;
    double rs2 = 0, rm2 = 0;
    for (int i = 0; i < D; i++) {
        r2[i] = vbuf[i] - inter - slope * (i - t0c);
        rs2 += r2[i] * r2[i];
        if (fabs(r2[i]) > rm2) rm2 = fabs(r2[i]);
    }
    f[7] = sqrt(rs2 / D); f[8] = rm2;
    for (int k = 1; k <= 8; k++) {
        double a = 0, b = 0;
        for (int i = 0; i < D; i++) {
            double th = 2.0 * M_PI * k * i / D;
            a += vbuf[i] * cos(th); b += vbuf[i] * sin(th);
        }
        f[8 + k] = sqrt(a * a + b * b);
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw != (long)(8 + 4 * (3 * F))) { fprintf(stderr, "bad weights size\n"); return 3; }
    int32_t magic, d;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4);
    if (magic != MAGIC || d != D) { fprintf(stderr, "bad weights\n"); return 3; }
    const float *mu = (const float *)(wb + 8);
    const float *invsd = mu + F;
    const float *w = invsd + F;
    float bf; memcpy(&bf, w + F, 4);
    double b = bf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[F];
    unsigned char cls[1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        featurize(xi, f);
        double s = b;
        for (int j = 0; j < F; j++) s += w[j] * ((f[j] - mu[j]) * invsd[j]);
        cls[0] = s > 0.0 ? 1 : 0;
        put_rec(stdout, cls, 1);
    }
    return 0;
}
```