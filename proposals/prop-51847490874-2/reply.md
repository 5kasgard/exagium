```hypothesis
Family: label-resfeat — a robust baseline + residual feature detector with a small logistic head (not a per-byte table model).
Why: anomalies are defined as injected spikes, level shifts, or frequency changes on top of a noisy sinusoid. A per-position robust baseline (median/MAD over training windows) removes the common sinusoid shape, leaving residuals where all three anomaly types are visible in simple statistics: mean residual (level shift), max/min residual and max jumps (spikes), residual roughness and lag-1 autocorrelation (frequency change). A linear head over these 8 features should beat label-linear's per-byte linear model, which cannot easily express "max jump" style checks, at a tiny CPU cost (one pass over 64 bytes, no big table lookups).
Falsification: if the sinusoid phase/amplitude varies so much that per-position medians are not a usable baseline, dev accuracy will fall to the majority floor (~0.90) or below label-linear; then this family should be dropped.
Cost: O(d) work per item, weights file only a few KB, far fewer instructions per item than table or KNN families.
```

```python
"""Residual-feature detector family for label tasks with fixed-size ordinal byte items.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG, single thread)
Fit a robust per-position baseline (median, MAD-scale) on the training windows; map each window to 8 residual
features (mean, max, -min, std, max |diff|, max 2-step jump, mean |r|, lag-1 autocorr); standardize the features
by their training moments; train a softmax logistic head (full-batch Adam, fixed iterations, L2).
Weights format: int32 magic 0x31534552, d, F, C; float32 m[d], s[d], fmu[F], fsd[F], W[F*C], b[C]."""
import json, struct, sys

import numpy as np

FEATS = 8
ITERS, LR, L2 = 4000, 0.05, 1e-3
MAGIC = 0x31534552  # "RES1"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X, m, s):
    R = (X - m) / s
    f1 = R.mean(1)
    f2 = R.max(1)
    f3 = -R.min(1)
    f4 = R.std(1)
    f5 = np.abs(np.diff(R, axis=1)).max(1)
    f6 = np.abs(R[:, 2:] - R[:, :-2]).max(1) if R.shape[1] > 2 else np.zeros(len(R))
    f7 = np.abs(R).mean(1)
    f8 = (R[:, :-1] * R[:, 1:]).mean(1)
    return np.stack([f1, f2, f3, f4, f5, f6, f7, f8][:FEATS], axis=1)


def softmax(z):
    z = z - z.max(1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(1, keepdims=True)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)

    # robust per-position baseline from training windows
    m = np.median(X, axis=0)
    mad = np.median(np.abs(X - m), axis=0)
    s = 1.4826 * mad
    s[s < 1e-6] = X.std(0)[s < 1e-6]
    s[s < 1e-6] = 1.0

    F = feats(X, m, s)
    fmu, fsd = F.mean(0), F.std(0)
    fsd[fsd < 1e-9] = 1.0
    Z = ((F - fmu) / fsd).astype(np.float64)

    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((FEATS, C))
    b = np.zeros(C)
    mw = np.zeros_like(W); vw = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, ITERS + 1):
        P = softmax(Z @ W + b)
        G = (P - Y) / n
        gw = Z.T @ G + L2 * W
        gb = G.sum(0)
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", MAGIC, d, FEATS, C)
    out += m.astype("<f4").tobytes() + s.astype("<f4").tobytes()
    out += fmu.astype("<f4").tobytes() + fsd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Residual-feature detector: ./infer weights.bin in.rec N
 * Reads the robust baseline (m, s), feature standardization (fmu, fsd) and a softmax linear head (W, b)
 * from weights.bin; for each d-byte record computes the 8 residual features and outputs the argmax class
 * (first max wins) as one byte. Format: see train.py. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FEATS 8
#define MAGIC 0x31534552 /* "RES1" */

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4];
    memcpy(hd, wb, 16);
    if (hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (F != FEATS || d < 3 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * d + 2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *m = (const float *)(wb + 16);
    const float *s = m + d;
    const float *fmu = s + d;
    const float *fsd = fmu + F;
    const float *W = fsd + F;
    const float *b = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char fbuf[4];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double R[4096];
        if (d > 4096) { fprintf(stderr, "record too long\n"); return 3; }
        double f[FEATS];
        double sum = 0.0, sum2 = 0.0, aabs = 0.0, maxv = -1e300, minv = 1e300;
        double d1 = 0.0, d2 = 0.0, ac = 0.0;
        for (int j = 0; j < d; j++) {
            R[j] = ((double)xi[j] - m[j]) / s[j];
            sum += R[j]; sum2 += R[j] * R[j]; aabs += fabs(R[j]);
            if (R[j] > maxv) maxv = R[j];
            if (R[j] < minv) minv = R[j];
            if (j > 0) { double a = fabs(R[j] - R[j - 1]); if (a > d1) d1 = a; }
            if (j > 1) { double a = fabs(R[j] - R[j - 2]); if (a > d2) d2 = a; }
        }
        double mu = sum / d;
        for (int j = 0; j + 1 < d; j++) ac += R[j] * R[j + 1];
        f[0] = mu;
        f[1] = maxv;
        f[2] = -minv;
        f[3] = sqrt(sum2 / d - mu * mu);
        f[4] = d1;
        f[5] = d2;
        f[6] = aabs / d;
        f[7] = ac / (d - 1);
        double sc[256], best;
        int bestc = 0;
        for (int c = 0; c < C; c++) {
            double z = b[c];
            for (int j = 0; j < F; j++) z += ((f[j] - fmu[j]) / fsd[j]) * W[(long)j * C + c];
            sc[c] = z;
            if (c == 0 || z > best) { best = z; bestc = c; }
        }
        (void)sc;
        fbuf[0] = (unsigned char)bestc;
        put_rec(stdout, fbuf, 1);
    }
    return 0;
}
```