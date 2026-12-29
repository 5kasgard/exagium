```hypothesis
Family: label-speclog — deterministic spectral/deviation features + logistic head (a new family: fixed feature engineering, not a table/GBDT/KNN model).
Why: anomalies here are structured (isolated ±8sd spike, +6sd level shift, frequency change), so 17 cheap features (mean, std, min, max, mean/max abs residual, max jump, half-window mean shift, first-difference std, DFT power at 8 bins) separate them far better than 64 raw z-scored bytes fed to a linear table, which must spend capacity learning time structure.
The model is tiny (17 features x 2 classes), so inference should be ~an order of magnitude fewer instructions per item than label-linear's 64x256 table lookups.
Train: standardized features, unweighted logistic regression with Adam, fixed iterations, no RNG (byte-deterministic by construction).
Falsification: if dev accuracy <= label-linear's or spikes/shifts leak into normal windows' residual/DFT features (poor separation), the family fails; check confusion on the tuning split (last 20% of train.in).
```
```python
"""label-speclog: deterministic spectral/deviation features + logistic head for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG, single thread)
Features (17): mean, std, min, max, mean|x-mean|, max|x-mean|, max|diff|, |mean(last32)-mean(first32)|,
std(diff), DFT power at k=1..8 (x = byte*8/255 - 4). Standardized by train stats; L2 logistic, Adam.
weights.bin: int32 magic 0x31464E41, d, F, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, math, struct, sys

import numpy as np

D, BINS, STEPS, LR, L2 = 64, 8, 4000, 0.05, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(V):
    n = V.shape[0]
    mean = V.mean(axis=1, keepdims=True)
    res = np.abs(V - mean)
    dif = np.diff(V, axis=1)
    half = np.abs(V[:, D // 2:].mean(axis=1) - V[:, :D // 2].mean(axis=1))[:, None]
    t = np.arange(D)
    ph = 2.0 * math.pi * np.outer(np.arange(1, BINS + 1), t) / D
    Ck = V @ np.cos(ph).T
    Sk = V @ np.sin(ph).T
    pw = (Ck * Ck + Sk * Sk) / D
    return np.concatenate([
        mean, np.sqrt(((V - mean) ** 2).mean(axis=1, keepdims=True)),
        V.min(axis=1, keepdims=True), V.max(axis=1, keepdims=True),
        res.mean(axis=1, keepdims=True), res.max(axis=1, keepdims=True),
        np.abs(dif).max(axis=1, keepdims=True), half,
        dif.std(axis=1, keepdims=True), pw,
    ], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    V = X * 8.0 / 255.0 - 4.0
    F = features(V)
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = np.concatenate([(F - mu) / sd, np.ones((len(F), 1))], axis=1)  # last col = bias
    W = np.zeros((Z.shape[1], C))  # last row = bias, no L2 on it
    m = np.zeros_like(W); v2 = np.zeros_like(W)
    Y = np.zeros((len(y), C)); Y[np.arange(len(y)), y] = 1.0
    n = len(y)
    for t in range(1, STEPS + 1):
        S = Z @ W
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        Gw = G.copy(); Gw[:, :] *= (Z[:, :-1][:, :1] if False else 1.0)  # no-op; L2 mask below
        grad = Z.T @ G
        reg = np.zeros_like(W); reg[:-1] = L2 * W[:-1]
        grad += reg
        m = 0.9 * m + 0.1 * grad
        v2 = 0.999 * v2 + 0.001 * grad * grad
        W -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v2 / (1 - 0.999 ** t)) + 1e-8)
    Wf, bf = W[:-1], W[-1]
    out = struct.pack("<4i", 0x31464E41, D, Z.shape[1] - 1, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += Wf.astype("<f4").tobytes() + bf.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-speclog: ./infer weights.bin in.rec N
 * Features (17) from 64 bytes: mean, std, min, max, mean|x-m|, max|x-m|, max|diff|,
 * |mean(last32)-mean(first32)|, std(diff), DFT power k=1..8 (x = byte*8/255 - 4).
 * weights.bin: int32 magic 0x31464E41, d, F, C; float32 mu[F], sd[F], W[F][C], b[C].
 * Output: one byte per record, the argmax class (first max wins). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define F 17
#define BINS 8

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

static void features(const unsigned char *xb, double *f) {
    double v[D], dif[D - 1], m = 0, mn = 1e300, mx = -1e300, mad = 0, maxres = 0, maxjump = 0;
    double halfa = 0, halfb = 0, dm = 0, dv = 0;
    for (int i = 0; i < D; i++) { v[i] = xb[i] * 8.0 / 255.0 - 4.0; m += v[i]; }
    m /= D;
    for (int i = 0; i < D; i++) {
        double r = fabs(v[i] - m);
        if (v[i] < mn) mn = v[i];
        if (v[i] > mx) mx = v[i];
        mad += r; if (r > maxres) maxres = r;
        if (i) { double j = fabs(v[i] - v[i - 1]); if (j > maxjump) maxjump = j; }
        if (i < D / 2) halfa += v[i]; else halfb += v[i];
    }
    mad /= D;
    for (int i = 0; i < D - 1; i++) dif[i] = v[i + 1] - v[i];
    for (int i = 0; i < D - 1; i++) dm += dif[i];
    dm /= D - 1;
    for (int i = 0; i < D - 1; i++) dv += (dif[i] - dm) * (dif[i] - dm);
    dv = sqrt(dv / (D - 1));
    f[0] = m; f[1] = 0; f[2] = mn; f[3] = mx; f[4] = mad; f[5] = maxres;
    f[6] = maxjump; f[7] = fabs(halfb - halfa) / (D / 2); f[8] = dv;
    for (int k = 1; k <= BINS; k++) {
        double cs = 0, sn = 0;
        for (int i = 0; i < D; i++) {
            double ph = 2.0 * M_PI * k * i / D;
            cs += v[i] * cos(ph); sn += v[i] * sin(ph);
        }
        f[8 + k] = (cs * cs + sn * sn) / D;
    }
    /* std needs the mean first: recompute properly */
    double s2 = 0;
    for (int i = 0; i < D; i++) s2 += (v[i] - m) * (v[i] - m);
    f[1] = sqrt(s2 / D);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31464E41) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], nf = hd[2], C = hd[3];
    if (d != D || nf != F || C < 1 || C > 256 ||
        nw != 16 + 4L * (nf + nf + (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + nf;
    const float *W = sd + nf, *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[F];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        double s[256];
        for (int c = 0; c < C; c++) {
            double a = b[c];
            for (int j = 0; j < F; j++) a += (double)((f[j] - (double)mu[j]) / (double)sd[j]) * (double)W[(long)j * C + c];
            s[c] = a;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```