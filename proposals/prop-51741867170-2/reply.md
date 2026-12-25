```hypothesis
Family: label-featlin — hand-crafted signal features (level, spread, spike ratios, and DFT magnitudes of the
window and its first difference) + a multinomial logistic head trained in Python, with inference recomputing
features in C (libm cos/sin). Unlike label-linear (a per-byte lookup table, i.e. a pointwise nonlinearity), this
sees the whole window at once: level shifts change the mean, spikes dominate max|y-mean|/std and max|diff|,
and frequency changes move DFT energy between k bins. 13 standardized features make the model low-capacity but
well-matched to the three injected anomaly types, and inference is ~13 fused multiply-adds plus a small DFT
(≈64·8 sin/cos) per item — far cheaper per item than the table-MLP families. Fail signal: if dev accuracy of
this family does not exceed label-linear's on this card, the injected anomalies are not captured by global
spectral/shape statistics and the family should be dropped.
```

```python
"""label-featlin: hand-crafted window features + multinomial logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features (double precision): mean, std, max|y-mean|/std, std(diff), max|diff|/std(diff),
DFT magnitudes k=1..4 of y and of diff(y) (2/L scale). Standardized on training stats; full-batch
Adam (lr 0.05, 4000 steps, L2 1e-3) on the softmax loss. Weights file:
int32 magic 0x46454331, d, F, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

SEED, LR, L2, STEPS = 1, 0.05, 1e-3, 4000
MAGIC = 0x46454331


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    y = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n, d = y.shape
    mu = y.mean(axis=1, keepdims=True)
    sd = y.std(axis=1)
    maxdev = np.abs(y - mu).max(axis=1)
    dif = np.diff(y, axis=1)
    dsd = dif.std(axis=1)
    maxdif = np.abs(dif).max(axis=1)

    def dft(V, k):
        L = V.shape[1]
        ang = -2.0 * np.pi * k * np.arange(L) / L
        return np.abs(V @ np.cos(ang) + 1j * (V @ np.sin(ang))) * 2.0 / L

    cols = [mu[:, 0], sd,
            np.where(sd > 1e-9, maxdev / np.maximum(sd, 1e-9), 0.0),
            dsd,
            np.where(dsd > 1e-9, maxdif / np.maximum(dsd, 1e-9), 0.0)]
    for k in range(1, 5):
        cols.append(dft(y, k))
    for k in range(1, 5):
        cols.append(dft(dif, k))
    return np.stack(cols, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X[:1]).shape[1]
    Fe = features(X)
    mu, sd = Fe.mean(axis=0), Fe.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = ((Fe - mu) / sd).astype(np.float64)
    n = len(Z)
    rng = np.random.default_rng(SEED)
    W = np.zeros((F, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, STEPS + 1):
        S = Z @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(n), y] -= 1.0
        gW = Z.T @ P / n + L2 * W
        gb = P.sum(axis=0) / n
        for p, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    del rng
    out = struct.pack("<4i", MAGIC, X.shape[1], F, C)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W.astype("<f8").tobytes() + b.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlin: ./infer weights.bin in.rec N — recomputes window features in C, applies a linear head,
 * writes one byte (argmax class) per record. Weights format: see train.py (magic 0x46454331). */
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

static double dft_mag(const double *v, int L, int k) {
    double re = 0.0, im = 0.0;
    for (int j = 0; j < L; j++) {
        double a = -2.0 * M_PI * (double)k * (double)j / (double)L;
        re += v[j] * cos(a); im += v[j] * sin(a);
    }
    return 2.0 / (double)L * sqrt(re * re + im * im);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t hd[4];
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(hd, wb, 16);
    if (hd[0] != 0x46454331) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d < 2 || F < 1 || C < 1 || C > 256 ||
        nw != 16L + 8L * (2L * F + (long)F * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 16);
    const double *sd = mu + F;
    const double *W = sd + F;
    const double *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *yv = malloc(sizeof(double) * d);
    double *dv = malloc(sizeof(double) * (d - 1));
    double *fe = malloc(sizeof(double) * F);
    double *sc = malloc(sizeof(double) * C);
    int Ld = d - 1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double m = 0.0;
        for (int j = 0; j < d; j++) { yv[j] = (double)xi[j] / 255.0 * 8.0 - 4.0; m += yv[j]; }
        m /= (double)d;
        double var = 0.0, maxdev = 0.0;
        for (int j = 0; j < d; j++) {
            double e = yv[j] - m;
            var += e * e;
            double ae = e > 0 ? e : -e;
            if (ae > maxdev) maxdev = ae;
        }
        double sdv = sqrt(var / (double)d);
        double dvar = 0.0, maxdif = 0.0;
        for (int j = 0; j < Ld; j++) {
            dv[j] = yv[j + 1] - yv[j];
            dvar += dv[j] * dv[j];
            double ad = dv[j] > 0 ? dv[j] : -dv[j];
            if (ad > maxdif) maxdif = ad;
        }
        double dsd = sqrt(dvar / (double)Ld);
        double dm = 0.0, dvar2 = 0.0;
        for (int j = 0; j < Ld; j++) dm += dv[j];
        dm /= (double)Ld;
        for (int j = 0; j < Ld; j++) { double e = dv[j] - dm; dvar2 += e * e; }
        double dsd2 = sqrt(dvar2 / (double)Ld);
        fe[0] = m;
        fe[1] = sdv;
        fe[2] = sdv > 1e-9 ? maxdev / sdv : 0.0;
        fe[3] = dsd;
        fe[4] = dsd > 1e-9 ? maxdif / dsd : 0.0;
        int f = 5;
        for (int kk = 1; kk <= 4; kk++) fe[f++] = dft_mag(yv, d, kk);
        for (int kk = 1; kk <= 4; kk++) fe[f++] = dft_mag(dv, Ld, kk);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < F; j++) {
                double z = (fe[j] - mu[j]) / sd[j];
                s += z * W[(long)j * C + c];
            }
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```