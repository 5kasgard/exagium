```hypothesis
Family: label-statfeat — handcrafted temporal/statistical features + a small logistic (softmax) head.
The three anomaly types have direct statistical signatures: spikes → extreme deviation from the mean and
large second differences; level shift → shifted global/segment means; frequency change → excess
first-difference energy. A 14-feature linear model on these should separate them far better than a
linear model on raw per-byte tables (label-linear), at ~100x lower inference cost (no 64x256 table lookups).
Risk: if the injected anomalies are subtler than assumed (e.g. small level shifts inside smooth noise),
the fixed features may miss them and dev accuracy would fall to ~majority floor (0.9) or below label-linear;
that result would show the feature set, not the family, is wrong.
```

```python
"""label-statfeat: handcrafted temporal/spectral statistics + softmax head for the anomaly card.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (on dequantized samples x = byte/255*8 - 4):
  mean, std, max |x-mu|/sd, max |2nd diff|/sd, mean diff^2/sd^2,
  8 segment(8) mean deviations from global mean / sd, |mean(h1)-mean(h2)|/sd.
Weights: int32 magic 0x53463131, nfeat F, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

SEED, LR, L2, STEPS = 1, 0.05, 1e-4, 4000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    mu = x.mean(axis=1, keepdims=True)
    sd = x.std(axis=1, keepdims=True) + 1e-9
    z = (x - mu) / sd
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, n=2, axis=1)
    seg = x.reshape(x.shape[0], 8, 8).mean(axis=2)
    half = x.shape[1] // 2
    f = np.concatenate([
        mu[:, 0:1],
        sd[:, 0:1],
        np.abs(z).max(axis=1, keepdims=True),
        (np.abs(d2).max(axis=1) / sd[:, 0])[:, None],
        ((d1 ** 2).mean(axis=1) / (sd[:, 0] ** 2))[:, None],
        (seg - mu) / sd,
        (np.abs(x[:, :half].mean(1) - x[:, half:].mean(1)) / sd[:, 0])[:, None],
    ], axis=1)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    mu, sd = F.mean(0), F.std(0) + 1e-9
    Z = ((F - mu) / sd).astype(np.float64)
    n, k = Z.shape
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    rng = np.random.default_rng(SEED)
    W = rng.normal(0, 0.01, (k, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, STEPS + 1):
        S = Z @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x53463131, k, C, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-statfeat infer: ./infer weights.bin in.rec N
 * Recomputes the 14 handcrafted features per 64-byte record and applies a softmax linear head.
 * Format: int32 magic 0x53463131, nfeat F, C, pad; float32 mu[F], sd[F], W[F][C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NSEG 8
#define HALF (D / 2)
#define MAXF 16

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

static void features(const unsigned char *xi, double *f) {
    double x[D], mu = 0.0, sd = 0.0;
    for (int i = 0; i < D; i++) { x[i] = xi[i] * (8.0 / 255.0) - 4.0; mu += x[i]; }
    mu /= D;
    for (int i = 0; i < D; i++) sd += (x[i] - mu) * (x[i] - mu);
    sd = sqrt(sd / D) + 1e-9;
    double maxdev = 0.0, maxd2 = 0.0, e1 = 0.0;
    for (int i = 0; i < D; i++) {
        double dev = fabs(x[i] - mu) / sd;
        if (dev > maxdev) maxdev = dev;
        if (i >= 2) {
            double d2 = x[i] - 2.0 * x[i - 1] + x[i - 2];
            if (fabs(d2) > maxd2) maxd2 = fabs(d2);
        }
        if (i >= 1) e1 += (x[i] - x[i - 1]) * (x[i] - x[i - 1]);
    }
    int p = 0;
    f[p++] = mu;
    f[p++] = sd;
    f[p++] = maxdev;
    f[p++] = maxd2 / sd;
    f[p++] = (e1 / (D - 1)) / (sd * sd);
    for (int s = 0; s < NSEG; s++) {
        double sm = 0.0;
        for (int i = s * (D / NSEG); i < (s + 1) * (D / NSEG); i++) sm += x[i];
        sm /= (D / NSEG);
        f[p++] = (sm - mu) / sd;
    }
    double h1 = 0.0, h2 = 0.0;
    for (int i = 0; i < HALF; i++) { h1 += x[i]; h2 += x[i + HALF]; }
    h1 /= HALF; h2 /= HALF;
    f[p++] = fabs(h1 - h2) / sd;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || wb[0] != 0x31 || wb[1] != 0x31 || wb[2] != 0x46 || wb[3] != 0x53) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F, C;
    memcpy(&F, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (F < 1 || F > MAXF || C < 1 || C > 256 ||
        nw != 16L + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[MAXF], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < F; j++) s += ((f[j] - mu[j]) / sd[j]) * W[(long)j * C + c];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```