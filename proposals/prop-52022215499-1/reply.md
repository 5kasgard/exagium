```hypothesis
Family: label-anofeat — a hand-crafted feature extractor + logistic regression ("anomaly feature detector").
The injected anomalies (spike, level shift, frequency change) have simple time/frequency signatures that a
linear model on raw bytes must approximate with many per-byte weights. I extract 12 interpretable features per
64-sample window: mean, std, max |z|, first-difference stats, half-mean gap, max 16-sample running-mean
deviation, >3-sigma count, kurtosis, max |diff|, and two half-window spectral-contrast features (15-bin
32-point DFT magnitude difference and dominant-bin difference). A logistic head on z-scored features should
separate the 10% anomalous windows far better than label-linear on raw bytes, at ~50x fewer multiply-adds per
item (no 64x256 table lookups accumulated; a few dozen flops). Failure mode: if the dev accuracy does not
beat the label-linear score (or cost per item is not lower), the features miss the injected anomaly modes.
```

```python
"""label-anofeat: hand-crafted anomaly features + logistic head for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (float64, computed identically in infer.c): see feats(). Weights file:
16-byte header (magic "ANF1", int32 nf, int32 C, int32 pad 0), then float64 mu[nf], sd[nf], W[nf][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.03, 1e-4, 64, 600000, 300
NF = 12
_MAGIC = b"ANF1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def feats(X):
    """X: float64 (n, 64) in signal units."""
    n = X.shape[0]
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True) + 1e-9
    z = (X - mu) / sd
    f0 = mu[:, 0]
    f1 = sd[:, 0]
    f2 = np.abs(z).max(axis=1)
    d = np.diff(X, axis=1)
    f3 = np.abs(d).mean(axis=1)
    f4 = d.std(axis=1)
    f5 = X[:, :32].mean(axis=1) - X[:, 32:].mean(axis=1)
    c = np.concatenate([np.zeros((n, 1)), np.cumsum(X, axis=1)], axis=1)
    sw = (c[:, 16:] - c[:, :-16]) / 16.0
    f6 = np.abs(sw - mu).max(axis=1)
    f7 = (np.abs(z) > 3.0).sum(axis=1).astype(np.float64)
    # 32-point DFT magnitudes (bins 1..15) of each half, no normalization
    t = np.arange(32, dtype=np.float64)
    k = np.arange(1, 16, dtype=np.float64)
    ang = 2.0 * math.pi / 32.0
    Cm = np.cos(ang * np.outer(k, t))            # (15, 32)
    Sm = np.sin(ang * np.outer(k, t))
    m1 = np.hypot(X[:, :32] @ Cm.T, X[:, :32] @ Sm.T)
    m2 = np.hypot(X[:, 32:] @ Cm.T, X[:, 32:] @ Sm.T)
    f8 = np.abs(m1 - m2).sum(axis=1) / ((m1 + m2).sum(axis=1) + 1e-9)
    f9 = (m1.argmax(axis=1) - m2.argmax(axis=1)).astype(np.float64)
    f10 = (z ** 4).mean(axis=1)
    f11 = np.abs(d).max(axis=1) / (f1 + 1e-9)
    return np.stack([f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11], axis=1)

def main():
    card = json.load(open(sys.argv[1]))
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    X = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    F = feats(X)
    n = F.shape[0]
    fm = F.mean(axis=0)
    fs = F.std(axis=0); fs[fs == 0] = 1.0
    Z = ((F - fm) / fs).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W = np.zeros((NF, C), np.float32)
    b = np.zeros(C, np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gW = z.T @ g + L2 * W
            gb = g.sum(axis=0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = _MAGIC + struct.pack("<3i", NF, C, 0)
    out += fm.astype("<f8").tobytes() + fs.astype("<f8").tobytes()
    out += W.astype("<f8").tobytes() + b.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Header: magic "ANF1", int32 nf, int32 C, int32 pad; then float64 mu[nf], sd[nf], W[nf][C], b[C].
 * Each input record is 64 bytes; output is one byte, the argmax class (first max wins). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define PI 3.14159265358979323846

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

static const double *g_mu, *g_sd, *g_W, *g_b;
static int g_nf, g_C;
static double g_cos[15][32], g_sin[15][32];

static void init_tables(void) {
    double ang = 2.0 * PI / 32.0;
    for (int k = 1; k <= 15; k++)
        for (int i = 0; i < 32; i++) {
            g_cos[k - 1][i] = cos(ang * (double)k * (double)i);
            g_sin[k - 1][i] = sin(ang * (double)k * (double)i);
        }
}

/* features: f[0..nf-1] from 64 signal values x */
static void features(const double *x, double *f) {
    double mu = 0.0;
    for (int i = 0; i < D; i++) mu += x[i];
    mu /= D;
    double var = 0.0;
    for (int i = 0; i < D; i++) { double dv = x[i] - mu; var += dv * dv; }
    double sd = sqrt(var / D) + 1e-9;
    double z[D];
    for (int i = 0; i < D; i++) z[i] = (x[i] - mu) / sd;
    f[0] = mu; f[1] = sd;
    double mabsz = 0.0;
    for (int i = 0; i < D; i++) if (fabs(z[i]) > mabsz) mabsz = fabs(z[i]);
    f[2] = mabsz;
    double sabs = 0.0, sdif = 0.0, mdif = 0.0, mk4 = 0.0, cnt3 = 0.0;
    for (int i = 0; i < D - 1; i++) {
        double d = x[i + 1] - x[i];
        sabs += fabs(d); sdif += d * d;
        if (fabs(d) > mdif) mdif = fabs(d);
    }
    f[3] = sabs / (D - 1);
    double dm = f[3], dvar = sdif / (D - 1) - dm * dm;
    f[4] = sqrt(dvar > 0.0 ? dvar : 0.0);
    double m1 = 0.0, m2 = 0.0;
    for (int i = 0; i < 32; i++) { m1 += x[i]; m2 += x[i + 32]; }
    f[5] = m1 / 32.0 - m2 / 32.0;
    double maxsw = 0.0;
    for (int j = 0; j + 16 <= D; j++) {
        double s = 0.0;
        for (int i = 0; i < 16; i++) s += x[j + i];
        double dv = fabs(s / 16.0 - mu);
        if (dv > maxsw) maxsw = dv;
    }
    f[6] = maxsw;
    for (int i = 0; i < D; i++) {
        if (fabs(z[i]) > 3.0) cnt3 += 1.0;
        mk4 += z[i] * z[i] * z[i] * z[i];
    }
    f[7] = cnt3;
    f[10] = mk4 / D;
    f[11] = mdif / (sd + 1e-9);
    /* half spectra, bins 1..15 */
    double m1r[15], m1i[15], m2r[15], m2i[15], s1 = 0.0, s2 = 0.0, dsum = 0.0;
    int k1 = 0, k2 = 0;
    for (int k = 0; k < 15; k++) {
        double re1 = 0.0, im1 = 0.0, re2 = 0.0, im2 = 0.0;
        for (int i = 0; i < 32; i++) {
            re1 += x[i] * g_cos[k][i];      im1 += x[i] * g_sin[k][i];
            re2 += x[i + 32] * g_cos[k][i]; im2 += x[i + 32] * g_sin[k][i];
        }
        m1r[k] = sqrt(re1 * re1 + im1 * im1);
        m2r[k] = sqrt(re2 * re2 + im2 * im2);
        dsum += fabs(m1r[k] - m2r[k]);
        s1 += m1r[k]; s2 += m2r[k];
        if (m1r[k] > m1r[k1]) k1 = k;
        if (m2r[k] > m2r[k2]) k2 = k;
    }
    f[8] = dsum / (s1 + s2 + 1e-9);
    f[9] = (double)(k1 - k2);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "ANF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nf, C, pad;
    memcpy(&nf, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&pad, wb + 12, 4);
    if (nf < 1 || nf > 4096 || C < 1 || C > 256 || pad != 0 ||
        nw != 16L + 8L * ((long)nf * 2) + 8L * (long)nf * C + 8L * C) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    g_nf = nf; g_C = C;
    const double *mu = (const double *)(wb + 16);
    const double *sd = mu + nf;
    const double *W  = sd + nf;
    const double *b  = W + (long)nf * C;
    g_mu = mu; g_sd = sd; g_W = W; g_b = b;
    init_tables();
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double sig[D], f[64];
    double s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        for (int j = 0; j < D; j++) sig[j] = (double)xi[j] * (8.0 / 255.0) - 4.0;
        features(sig, f);
        for (int c = 0; c < g_C; c++) {
            double acc = g_b[c];
            for (int j = 0; j < g_nf; j++) acc += ((f[j] - g_mu[j]) / g_sd[j]) * g_W[(long)j * g_C + c];
            s[c] = acc;
        }
        unsigned char best = 0;
        for (int c = 1; c < g_C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```