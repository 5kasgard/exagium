```hypothesis
Family: label-featstat — hand-crafted signal-statistics features (level, spread, max pointwise deviation from local mean, max prefix/suffix mean shift, first five Fourier coefficients, first/second difference statistics) followed by L2-regularized softmax logistic regression trained with full-batch Adam.
Why: the three anomaly types (point spike, level shift, frequency change) are each nearly linearly separable in this feature space — a spike dominates the neighbor-residual and max-|diff| features, a level shift dominates the max-split-mean feature, and a frequency change redistributes Fourier energy — while raw byte tables (label-linear) must learn these shapes from scratch per byte position with 4000 examples. Z-scoring makes the model position- and phase-invariant, so it should generalize from train to dev/test well.
A result showing it does not: dev accuracy at or below label-linear's, or a large train/dev gap (overfit features), or near-majority accuracy (features miss the anomaly structure). Cost per item is ~O(d) fixed ops, comparable to or below the table family.
```

```python
"""Feature-statistics logistic family for fixed-size byte label tasks (label-featstat).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: no RNG, single thread)
Features per window (decoded v = x*8/255 - 4): mean, std, max |v_j - (v_{j-1}+v_{j+1})/2|,
max over splits of |prefix-mean - suffix-mean|, Fourier Re/Im for k=1..5, mean/max |first diff|,
mean/max |second diff|. Z-scored, softmax logistic, full-batch Adam, L2 1e-3, 4000 steps.
Weights format: int32 magic 0x46454131, d, F, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

STEPS, LR, L2 = 4000, 0.05, 1e-3


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    d = X.shape[1]
    v = X.astype(np.float32) * (np.float32(8.0) / np.float32(255.0)) - np.float32(4.0)
    f = [v.mean(1), v.std(1)]
    nb = (v[:, :-2] + v[:, 2:]) * np.float32(0.5)
    f.append(np.abs(v[:, 1:-1] - nb).max(1))
    c = np.cumsum(v.astype(np.float64), axis=1)
    tot = c[:, -1:]
    t = np.arange(1, d)
    pre = c[:, :-1] / t
    suf = (tot - c[:, :-1]) / (d - t)
    f.append(np.abs(pre - suf).max(1).astype(np.float32))
    j = np.arange(d)
    for k in range(1, 6):
        ang = (2.0 * np.pi * k / d) * j
        f.append((v @ np.cos(ang).astype(np.float32)) / np.float32(d))
        f.append((v @ np.sin(ang).astype(np.float32)) / np.float32(d))
    dv = np.diff(v, axis=1)
    f.append(np.abs(dv).mean(1))
    f.append(np.abs(dv).max(1))
    d2 = np.diff(v, 2, axis=1)
    f.append(np.abs(d2).mean(1))
    f.append(np.abs(d2).max(1))
    return np.stack(f, axis=1).astype(np.float64)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-6] = 1.0
    Z = (F - mu) / sd
    n, NF = Z.shape
    W = np.zeros((NF, C))
    b = np.zeros(C)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    Y = np.eye(C)[y]
    for t in range(1, STEPS + 1):
        S = Z @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        for p, g, m, vv in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m *= 0.9
            m += 0.1 * g
            vv *= 0.999
            vv += 0.001 * g * g
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x46454131, X.shape[1], NF, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Feature-statistics logistic family: ./infer weights.bin in.rec N
 * Recomputes the train.py feature vector per 64-byte window, z-scores it with stored
 * mu/sd, and outputs the argmax class byte. Format: see train.py. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXF 64
#define MAXD 64

static float COS[5][MAXD], SIN[5][MAXD];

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

static void feat(const unsigned char *x, int d, int F, float *f) {
    float v[MAXD];
    for (int j = 0; j < d; j++) v[j] = x[j] * (8.0f / 255.0f) - 4.0f;
    double mean = 0.0;
    for (int j = 0; j < d; j++) mean += v[j];
    mean /= d;
    double var = 0.0;
    for (int j = 0; j < d; j++) { double e = v[j] - mean; var += e * e; }
    f[0] = (float)mean;
    f[1] = (float)sqrt(var / d);
    float m = 0.0f;
    for (int j = 1; j + 1 < d; j++) {
        float r = fabsf(v[j] - 0.5f * (v[j - 1] + v[j + 1]));
        if (r > m) m = r;
    }
    f[2] = m;
    double csum[MAXD]; csum[0] = v[0];
    for (int j = 1; j < d; j++) csum[j] = csum[j - 1] + v[j];
    float ms = 0.0f;
    for (int t = 1; t < d; t++) {
        double pre = csum[t - 1] / t, suf = (csum[d - 1] - csum[t - 1]) / (d - t);
        float a = (float)fabs(pre - suf);
        if (a > ms) ms = a;
    }
    f[3] = ms;
    int o = 4;
    for (int k = 1; k <= 5 && o + 1 < F; k++) {
        double re = 0.0, im = 0.0;
        for (int j = 0; j < d; j++) { re += v[j] * COS[k - 1][j]; im += v[j] * SIN[k - 1][j]; }
        f[o++] = (float)(re / d);
        f[o++] = (float)(im / d);
    }
    float a1 = 0.0f, a1m = 0.0f, a2 = 0.0f, a2m = 0.0f;
    for (int j = 0; j + 1 < d; j++) { float g = fabsf(v[j + 1] - v[j]); a1 += g; if (g > a1m) a1m = g; }
    f[o++] = a1 / (d - 1); f[o++] = a1m;
    for (int j = 0; j + 2 < d; j++) { float g = fabsf(v[j + 2] - 2.0f * v[j + 1] + v[j]); a2 += g; if (g > a2m) a2m = g; }
    f[o++] = a2 / (d - 2); f[o++] = a2m;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46454131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (C < 1 || C > 256 || F < 1 || F > MAXF || d != MAXD ||
        nw != 16 + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    for (int k = 0; k < 5; k++)
        for (int j = 0; j < d; j++) {
            double ang = 2.0 * M_PI * (k + 1) * j / d;
            COS[k][j] = (float)cos(ang);
            SIN[k][j] = (float)sin(ang);
        }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float f[MAXF], s[256];
    unsigned char best = 0, out = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        feat(xi, d, F, f);
        for (int j = 0; j < F; j++) f[j] = (f[j] - mu[j]) / sd[j];
        best = 0;
        for (int c = 0; c < C; c++) {
            float sc = b[c];
            const float *w = W + (long)c;
            for (int j = 0; j < F; j++) sc += f[j] * w[(long)j * C];
            s[c] = sc;
            if (c > 0 && sc > s[best]) best = (unsigned char)c;
        }
        out = best;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```