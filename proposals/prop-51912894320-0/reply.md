```hypothesis
Family: label-spect — a small spectral + residual-feature logistic model ("Fourier probe").
Why: normal windows are a single noisy sinusoid, so their 64-point power spectrum is concentrated
in one DFT bin; frequency-change windows show two comparable peaks, spike windows show one huge
outlier after the dominant sinusoid is subtracted, and level-shift windows show a first-half vs
second-half mean gap. A ~39-feature logistic model on these physically-motivated features should
separate the 10% anomalous windows far better than a linear model on raw byte tables (label-linear),
because the features are invariant to phase/noise and directly encode the three injected anomaly types.
Cost: one 64-point DFT (32 bins) per item with precomputed trig tables — a few thousand multiply-adds,
comparable to or cheaper than the 64x256 table walk of label-linear.
Falsification: if dev accuracy of label-spect is not above label-linear's (or does not match it at
lower ns/item), the features do not capture the injected anomalies and the family should be dropped.
```

```python
"""label-spect: spectral + residual features + logistic regression for 64-sample anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG needed)
Features (per window x, de-quantized to approx volts, sd = std(x)):
  0..31  normalized power spectrum P_k/dom for DFT bins k=1..32
  32     dom / (64*var)                 (peak prominence)
  33     second-peak / dom              (two-peak signature of a frequency change)
  34     max |residual| / sd            (spike, residual after removing dominant sinusoid + mean)
  35     (mean 2nd half - mean 1st half)/sd   (level shift)
  36     std(residual)/sd
  37     mean/sd
  38     sd
Model: L2-regularized logistic regression, full-batch Adam, fixed steps, zero init.
weights.bin: int32 magic 0x31465341, int32 nf=39, then float32 mean[39], sd[39], w[39], bias."""
import json, math, struct, sys

import numpy as np

NF = 39
MAGIC = 0x31465341  # "ASF1"
STEPS, LR, L2 = 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Xb):
    x = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = len(x)
    t = np.arange(64, dtype=np.float64)
    ang = 2.0 * np.pi * np.outer(np.arange(1, 33), t) / 64.0
    cs, sn = np.cos(ang), np.sin(ang)                      # (32, 64)
    A = x @ cs.T                                           # (n, 32)
    B = x @ sn.T
    P = A * A + B * B
    mean = x.mean(axis=1)
    sd = x.std(axis=1)
    var = sd * sd
    dom = P.max(axis=1)
    domj = P.argmax(axis=1)
    P2 = np.where(np.arange(32)[None, :] == domj[:, None], -np.inf, P).max(axis=1)
    kdom = domj + 1
    a = A[np.arange(n), domj]
    b = B[np.arange(n), domj]
    recon = a[:, None] * cs[kdom - 1] + b[:, None] * sn[kdom - 1]
    r = (x - mean[:, None]) - recon
    rmax = np.abs(r).max(axis=1)
    rstd = r.std(axis=1)
    half = x[:, 32:].mean(axis=1) - x[:, :32].mean(axis=1)
    eps = 1e-12
    F = np.empty((n, NF))
    F[:, :32] = P / (dom[:, None] + eps)
    F[:, 32] = dom / (64.0 * var + eps)
    F[:, 33] = P2 / (dom + eps)
    F[:, 34] = rmax / (sd + eps)
    F[:, 35] = half / (sd + eps)
    F[:, 36] = rstd / (sd + eps)
    F[:, 37] = mean / (sd + eps)
    F[:, 38] = sd
    return F


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    mu, sg = F.mean(axis=0), F.std(axis=0) + 1e-12
    Z = (F - mu) / sg
    n = len(Z)
    w = np.zeros(NF)
    bias = 0.0
    mw = np.zeros(NF); vw = np.zeros(NF)
    mb = vb = 0.0
    pos = y.sum(); neg = n - pos
    for t in range(1, STEPS + 1):
        z = Z @ w + bias
        p = 1.0 / (1.0 + np.exp(-z))
        g = (p - y) / n
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        bias -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<ii", MAGIC, NF)
    out += mu.astype("<f4").tobytes() + sg.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", bias)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-spect infer: ./infer weights.bin in.rec N
 * Recomputes the same 39 spectral/residual features as train.py (double precision, precomputed
 * trig tables) and applies the stored logistic weights. Output: one byte per record (0/1).
 * weights.bin: int32 magic 0x31465341, int32 nf, float32 mean[nf], sd[nf], w[nf], bias. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 39
#define D 64
#define MAGIC 0x31465341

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

static double g_cos[32][D], g_sin[32][D];

static void init_tables(void) {
    for (int j = 0; j < 32; j++)
        for (int i = 0; i < D; i++) {
            double a = 2.0 * M_PI * (j + 1) * i / 64.0;
            g_cos[j][i] = cos(a);
            g_sin[j][i] = sin(a);
        }
}

static void features(const unsigned char *xb, double *F) {
    double x[D], mean = 0.0, m2 = 0.0;
    for (int i = 0; i < D; i++) { x[i] = xb[i] * (8.0 / 255.0) - 4.0; mean += x[i]; }
    mean /= D;
    for (int i = 0; i < D; i++) { double d = x[i] - mean; m2 += d * d; }
    double var = m2 / D, sd = sqrt(var), eps = 1e-12;
    double A[32], B[32], P[32], dom = -1.0;
    int domj = 0;
    for (int j = 0; j < 32; j++) {
        double a = 0, b = 0;
        for (int i = 0; i < D; i++) { double v = x[i] - mean; a += v * g_cos[j][i]; b += v * g_sin[j][i]; }
        A[j] = a; B[j] = b; P[j] = a * a + b * b;
        if (P[j] > dom) { dom = P[j]; domj = j; }
    }
    double P2 = -1.0;
    for (int j = 0; j < 32; j++) if (j != domj && P[j] > P2) P2 = P[j];
    if (P2 < 0) P2 = 0.0;
    double rmax = 0, rsq = 0;
    for (int i = 0; i < D; i++) {
        double r = (x[i] - mean) - (A[domj] * g_cos[domj][i] + B[domj] * g_sin[domj][i]);
        double ar = fabs(r);
        if (ar > rmax) rmax = ar;
        rsq += r * r;
    }
    double rstd = sqrt(rsq / D);
    double half = 0;
    for (int i = 32; i < D; i++) half += x[i];
    for (int i = 0; i < 32; i++) half -= x[i];
    half /= 32.0;
    for (int j = 0; j < 32; j++) F[j] = P[j] / (dom + eps);
    F[32] = dom / (64.0 * var + eps);
    F[33] = P2 / (dom + eps);
    F[34] = rmax / (sd + eps);
    F[35] = half / (sd + eps);
    F[36] = rstd / (sd + eps);
    F[37] = mean / (sd + eps);
    F[38] = sd;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != MAGIC || nf != NF || nw != 8 + 12L * nf) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sg = mu + nf, *w = sg + nf;
    float bias; memcpy(&bias, w + nf, 4);
    init_tables();
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, F);
        double z = bias;
        for (int j = 0; j < NF; j++) z += w[j] * (F[j] - mu[j]) / sg[j];
        unsigned char out = z > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```