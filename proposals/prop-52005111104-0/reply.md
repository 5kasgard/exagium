```hypothesis
Family: label-afeat (anomaly handcrafted features + linear softmax). Instead of learning over raw bytes, train.py
decodes the 64 bytes to floats and extracts 13 interpretable features matched to the three anomaly types in the
card: spike (max deviation from mean, max |d1|, max |d2|, tail count), level shift (first-half vs second-half mean,
8-block mean deviation), frequency change (zero-crossing rate, second-diff/first-diff energy ratio, lag-1
autocorrelation), plus gross stats (mean, std, variance). A deterministic full-batch Adam logistic regression on
z-scored features should separate the three anomaly modes with far fewer parameters than the table model, so it
should beat label-linear (0.9595 @ 2394) at far lower cost (~200 instr/item). If dev accuracy lands below
label-linear, the feature set misses the anomaly modes and the family fails.
```
```python
"""label-afeat: handcrafted anomaly features + softmax for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seedless: zeros init)
train.py computes F=13 features per window, z-scores them, runs full-batch Adam softmax regression (L2),
and writes: int32 magic 0x46455231 ('AFR1'), F, C; float32 fm[F], invfs[F], W[C][F], b[C]."""
import json, struct, sys

import numpy as np

ITERS, LR, L2 = 2000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0          # decode bytes to signal
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True) + 1e-9
    dev = np.abs(x - mu)
    half = x[:, 32:].mean(axis=1) - x[:, :32].mean(axis=1)
    zc = np.diff(np.signbit(x - mu), axis=1).sum(axis=1) / (x.shape[1] - 1.0)
    e1 = (d1 ** 2).mean(axis=1)
    hf = (d2 ** 2).mean(axis=1) / (2.0 * e1 + 1e-9)
    blocks = x.reshape(x.shape[0], -1, 8).mean(axis=2)
    bmax = np.abs(blocks - mu).max(axis=1)
    ac = (x[:, :-1] * x[:, 1:]).mean(axis=1) / (sd[:, 0] ** 2 + 1e-9)
    tail = (dev > 3.0 * sd).sum(axis=1).astype(np.float64)
    return np.column_stack([
        mu[:, 0], sd[:, 0], dev.max(axis=1),
        np.abs(d1).max(axis=1), np.abs(d1).mean(axis=1), np.abs(d2).max(axis=1),
        half, zc, (x ** 2).mean(axis=1), hf, bmax, ac, tail,
    ])


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X[:1]).shape[1]
    Ftr = features(X)
    fm = Ftr.mean(axis=0)
    fs = Ftr.std(axis=0)
    fs[fs < 1e-9] = 1.0
    Z = (Ftr - fm) / fs
    n = Z.shape[0]
    W = np.zeros((C, F))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.eye(C)[y]
    for t in range(1, ITERS + 1):
        S = Z @ W.T + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = G.T @ Z + L2 * W
        gb = G.sum(axis=0)
        for p, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x46455231, F, C, 0)
    out += fm.astype("<f4").tobytes()
    out += (1.0 / fs).astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-afeat: ./infer weights.bin in.rec N
 * Recomputes the same 13 features as train.py from the raw bytes, z-scores with the stored
 * mean/inv-std, takes the argmax linear score. Weights: magic 0x46455231, F, C, 0; f32 fm[F],
 * invfs[F], W[C][F], b[C]. Output: one byte (class index) per input record. */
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

#define F 13

static void feats(const unsigned char *xi, int d, double *f) {
    double x[512];
    if (d < 8 || d > 512) { fprintf(stderr, "bad item length\n"); exit(3); }
    double mu = 0.0;
    for (int i = 0; i < d; i++) { x[i] = xi[i] * (8.0 / 255.0) - 4.0; mu += x[i]; }
    mu /= d;
    double sd = 0.0, e0 = 0.0;
    for (int i = 0; i < d; i++) { double t = x[i] - mu; sd += t * t; e0 += x[i] * x[i]; }
    sd = sqrt(sd / d) + 1e-9;
    double md1 = 0, ad1 = 0, md2 = 0, e1 = 0, e2 = 0, mdev = 0, tail = 0, zc = 0;
    for (int i = 0; i + 1 < d; i++) {
        double a = x[i + 1] - x[i];
        if (fabs(a) > md1) md1 = fabs(a);
        ad1 += fabs(a); e1 += a * a;
        if (i + 2 < d) {
            double b2 = x[i + 2] - 2 * x[i + 1] + x[i];
            if (fabs(b2) > md2) md2 = fabs(b2);
            e2 += b2 * b2;
        }
        if ((x[i] < mu) != (x[i + 1] < mu)) zc += 1.0;
    }
    for (int i = 0; i < d; i++) {
        double dv = fabs(x[i] - mu);
        if (dv > mdev) mdev = dv;
        if (dv > 3.0 * sd) tail += 1.0;
    }
    double half = 0.0;
    for (int i = d / 2; i < d; i++) half += x[i];
    for (int i = 0; i < d / 2; i++) half -= x[i];
    half /= (d - d / 2); half /= (double)(d / 2) > 0 ? (double)(d / 2) : 1.0;
    half *= (double)(d / 2) / (double)d * 2.0; /* (mean2 - mean1) */
    double bmax = 0.0;
    int nb = d / 8;
    if (nb < 1) nb = 1;
    for (int bI = 0; bI < nb; bI++) {
        double bm = 0.0;
        for (int i = bI * 8; i < (bI + 1) * 8 && i < d; i++) bm += x[i];
        bm /= 8.0;
        if (fabs(bm - mu) > bmax) bmax = fabs(bm - mu);
    }
    double ac = 0.0;
    for (int i = 0; i + 1 < d; i++) ac += (x[i] - mu) * (x[i + 1] - mu);
    ac /= (double)(d - 1) * sd * sd + 1e-9;
    f[0] = mu;
    f[1] = sd;
    f[2] = mdev;
    f[3] = md1;
    f[4] = ad1 / (d - 1);
    f[5] = md2;
    f[6] = half;
    f[7] = zc / (d - 1);
    f[8] = e0 / d;
    f[9] = e2 / (2.0 * e1 + 1e-9) * (double)(d - 2) / (double)(d - 1);
    f[10] = bmax;
    f[11] = ac;
    f[12] = tail;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || wb[0] != 0x31 || wb[1] != 0x52 || wb[2] != 0x46 || wb[3] != 0x46) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t Fh, C;
    memcpy(&Fh, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (Fh != F || C < 1 || C > 256 || nw != 16L + 8L * F + 4L * (long)C * (F + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *fm = (const float *)(wb + 16);
    const float *iv = fm + F;
    const float *W = iv + F;
    const float *b = W + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[F], s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        feats(xi, (int)k, f);
        for (int j = 0; j < F; j++) f[j] = (f[j] - (double)fm[j]) * (double)iv[j];
        int best = 0;
        for (int c = 0; c < C; c++) {
            double t = (double)b[c];
            const float *wc = W + (long)c * F;
            for (int j = 0; j < F; j++) t += (double)wc[j] * f[j];
            s[c] = t;
            if (c > 0 && s[c] > s[best]) best = c;
        }
        unsigned char out = (unsigned char)best;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```