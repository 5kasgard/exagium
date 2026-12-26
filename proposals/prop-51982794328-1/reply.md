```hypothesis
Family "statfeat-logit": hand-crafted statistical features of the 64-sample window (mean, std, min/max, first/second-difference stats, 8-block mean jumps, half-window mean shift, zero-crossing rate and magnitude stats of the detrended signal, block-mean spread, plus squares of the sharpest features) fed to a plain L2 logistic regression. The three injected anomaly types (spike, level shift, frequency change) each map directly onto one of these statistics, so a linear model on them should separate the classes almost perfectly — unlike raw-byte models (label-linear) it sees the anomalies instead of the carrier sinusoid. It should beat label-linear's ~0.96 while costing only a few hundred instructions per item (one pass over 64 bytes plus ~17 features). Falsified if dev accuracy stays near the 0.895 majority floor or below label-linear, which would mean the features don't isolate the injected perturbations.
```

```python
"""statfeat-logit: statistical anomaly features + L2 logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG)
weights.bin: int32 magic 0x46415431, F, C; float64 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x46415431
LR, ITERS, L2 = 0.5, 3000, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    y = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = y.shape[0]
    d1 = np.diff(y, axis=1)
    d2 = np.diff(d1, axis=1)
    ad1 = np.abs(d1)
    bm = y.reshape(n, 8, 8).mean(axis=2)
    bj = np.abs(np.diff(bm, axis=1)).max(axis=1)
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(y, axis=1)], axis=1)
    sm = np.empty_like(y)
    for i in range(64):
        lo, hi = max(0, i - 4), min(63, i + 4)
        sm[:, i] = (cs[:, hi + 1] - cs[:, lo]) / (hi - lo + 1)
    det = y - sm
    s = np.sign(det)
    zc = (s[:, 1:] != s[:, :-1]).sum(axis=1).astype(np.float64)
    base = np.stack([
        y.mean(1), y.std(1), y.min(1), y.max(1),
        ad1.mean(1), ad1.max(1), np.abs(d2).max(1),
        bj, y[:, 32:].mean(1) - y[:, :32].mean(1),
        zc, np.abs(det).mean(1), np.abs(det).max(1), bm.std(1),
    ], axis=1)
    sq = base[:, [5, 6, 7, 11]] ** 2
    return np.concatenate([base, sq], axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    F = feats(X)
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    n = Z.shape[0]
    W = np.zeros((F.shape[1], C))
    b = np.zeros(C)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    for _ in range(ITERS):
        S = Z @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        W -= LR * (Z.T @ G + L2 * W)
        b -= LR * G.sum(0)
    out = struct.pack("<3i", MAGIC, F.shape[1], C)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W.astype("<f8").tobytes() + b.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* statfeat-logit inference: ./infer weights.bin in.rec N
 * Recomputes the same statistical features as train.py (double precision) and
 * classifies with the stored logistic weights. Weights: int32 magic, F, C;
 * float64 mu[F], sd[F], W[F][C], b[C]. Output: one byte per record. */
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

static double ybuf[64], d1[63], d2[62], bm[8], sm[64], det[64], feat[17];

static void features(const unsigned char *x) {
    for (int i = 0; i < 64; i++) ybuf[i] = x[i] * (8.0 / 255.0) - 4.0;
    double sum = 0, sumsq = 0, mn = ybuf[0], mx = ybuf[0];
    for (int i = 0; i < 64; i++) {
        sum += ybuf[i]; sumsq += ybuf[i] * ybuf[i];
        if (ybuf[i] < mn) mn = ybuf[i];
        if (ybuf[i] > mx) mx = ybuf[i];
    }
    double mean = sum / 64.0;
    double var = sumsq / 64.0 - mean * mean;
    if (var < 0) var = 0;
    double a1sum = 0, a1max = 0, a2max = 0;
    for (int i = 0; i < 63; i++) {
        d1[i] = ybuf[i + 1] - ybuf[i];
        double a = fabs(d1[i]);
        a1sum += a;
        if (a > a1max) a1max = a;
    }
    for (int i = 0; i < 62; i++) {
        d2[i] = d1[i + 1] - d1[i];
        if (fabs(d2[i]) > a2max) a2max = fabs(d2[i]);
    }
    for (int bI = 0; bI < 8; bI++) {
        double s = 0;
        for (int i = 0; i < 8; i++) s += ybuf[bI * 8 + i];
        bm[bI] = s / 8.0;
    }
    double bj = 0;
    for (int i = 0; i < 7; i++) if (fabs(bm[i + 1] - bm[i]) > bj) bj = fabs(bm[i + 1] - bm[i]);
    double bsum = 0, bsq = 0;
    for (int i = 0; i < 8; i++) { bsum += bm[i]; bsq += bm[i] * bm[i]; }
    double bmean = bsum / 8.0;
    double bvar = bsq / 8.0 - bmean * bmean;
    if (bvar < 0) bvar = 0;
    double half = 0;
    for (int i = 32; i < 64; i++) half += ybuf[i];
    for (int i = 0; i < 32; i++) half -= ybuf[i];
    half /= 32.0;
    for (int i = 0; i < 64; i++) {
        int lo = i - 4 > 0 ? i - 4 : 0;
        int hi = i + 4 < 63 ? i + 4 : 63;
        double s = 0;
        for (int j = lo; j <= hi; j++) s += ybuf[j];
        sm[i] = s / (double)(hi - lo + 1);
        det[i] = ybuf[i] - sm[i];
    }
    int zc = 0;
    for (int i = 1; i < 64; i++) {
        int s0 = det[i - 1] > 0 ? 1 : (det[i - 1] < 0 ? -1 : 0);
        int s1 = det[i] > 0 ? 1 : (det[i] < 0 ? -1 : 0);
        if (s0 != s1) zc++;
    }
    double adet = 0, mdet = 0;
    for (int i = 0; i < 64; i++) {
        adet += fabs(det[i]);
        if (fabs(det[i]) > mdet) mdet = fabs(det[i]);
    }
    adet /= 64.0;
    feat[0] = mean;            feat[1] = sqrt(var);
    feat[2] = mn;              feat[3] = mx;
    feat[4] = a1sum / 63.0;    feat[5] = a1max;
    feat[6] = a2max;           feat[7] = bj;
    feat[8] = half;            feat[9] = (double)zc;
    feat[10] = adet;           feat[11] = mdet;
    feat[12] = sqrt(bvar);
    feat[13] = feat[5] * feat[5];
    feat[14] = feat[6] * feat[6];
    feat[15] = feat[7] * feat[7];
    feat[16] = feat[11] * feat[11];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || (nw & 7)) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F, C;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (magic != 0x46415431 || F < 1 || F > 1024 || C < 2 || C > 256 ||
        nw != 12 + 8L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 12);
    const double *sd = mu + F;
    const double *W = sd + F;
    const double *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi);
        double best = 0; unsigned char bi = 0;
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int f = 0; f < F; f++) s += (feat[f] - mu[f]) / sd[f] * W[(long)f * C + c];
            if (c == 0 || s > best) { best = s; bi = (unsigned char)c; }
        }
        unsigned char out[1] = {bi};
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(out, 1, 1, stdout);
    }
    return 0;
}
```