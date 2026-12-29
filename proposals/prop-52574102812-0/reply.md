```hypothesis
Family: label-anodet — an engineered-feature detector for anomaly windows. Each 64-sample byte window is
decoded to signal units and mapped to fixed features: raw samples, first/second differences, residual from a
5-sample moving average, and 8 scalar aggregates (mean, std, max/mean |diff|, max |2nd diff|, max/mean/std of
residual). A small ReLU MLP (32 hidden) is trained on these with Adam. Rationale: the three injected anomaly
types are exactly what these features expose — spikes blow up max|residual| and max|diff|, level shifts blow up
second differences and local residual energy, and frequency changes distort the raw-sample pattern — so a linear/
shallow model on this representation should beat logistic regression on raw z-scored bytes (label-linear) at
similar inference cost. Falsification: if dev accuracy of this family is <= label-linear's on the same split
(or costs >1.5x per item without an accuracy win), the hypothesis fails.
```

```python
"""label-anodet: engineered-feature anomaly detector for 64-sample byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per window (signal units v = b*8/255 - 4): 64 raw values, 63 first diffs, 62 second diffs,
64 residuals vs a 5-sample moving average (edge-truncated), 8 scalars (mean, std, max/mean |d1|,
max |d2|, max/mean/std of residual). Standardized, then one ReLU hidden layer (H=32) + softmax,
Adam lr 3e-3, L2 1e-4, minibatch 64, epochs min(100, ceil(600000/n)).
Weights: int32 magic 0x414E4F44, F, H, C; float32 mu[F], inv_sd[F], W1[F][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(V):
    n = V.shape[0]
    d1 = np.diff(V, axis=1)
    d2 = np.diff(V, 2, axis=1)
    c = np.zeros((n, 65))
    c[:, 1:] = np.cumsum(V, axis=1)
    ma = np.empty_like(V)
    for i in range(V.shape[1]):
        lo, hi = max(i - 2, 0), min(i + 3, V.shape[1])
        ma[:, i] = (c[:, hi] - c[:, lo]) / (hi - lo)
    e = V - ma
    scal = np.stack([V.mean(1), V.std(1), np.abs(d1).max(1), np.abs(d1).mean(1),
                     np.abs(d2).max(1), np.abs(e).max(1), np.abs(e).mean(1), e.std(1)], axis=1)
    return np.concatenate([V, d1, d2, e, scal], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    V = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    Ffeat = feats(V)
    n, F = Ffeat.shape
    mu = Ffeat.mean(0)
    sd = Ffeat.std(0)
    sd[sd == 0] = 1.0
    inv = 1.0 / sd
    Z = ((Ffeat - mu) * inv).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x414E4F44, F, H, C)
    out += mu.astype("<f4").tobytes() + inv.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anodet: ./infer weights.bin in.rec N
 * Reads N records of 64 bytes each; writes N 1-byte records (class index).
 * Weights: int32 magic 0x414E4F44, F, H, C; float32 mu[F], inv_sd[F], W1[F][H], b1[H], W2[H][C], b2[C].
 * Features (double, matching train.py): raw, d1, d2, residual vs 5-sample moving average, 8 scalars. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define F_RAW 261 /* 64 + 63 + 62 + 64 + 8 */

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

static void features(const unsigned char *b, double *f) {
    double V[D], c[D + 1], e[D];
    for (int i = 0; i < D; i++) V[i] = b[i] * 8.0 / 255.0 - 4.0;
    memcpy(f, V, sizeof V);
    for (int i = 0; i < D - 1; i++) f[D + i] = V[i + 1] - V[i];
    for (int i = 0; i < D - 2; i++) f[2 * D - 1 + i] = V[i + 2] - 2.0 * V[i + 1] + V[i];
    c[0] = 0.0;
    for (int i = 0; i < D; i++) c[i + 1] = c[i] + V[i];
    for (int i = 0; i < D; i++) {
        int lo = i - 2 < 0 ? 0 : i - 2, hi = i + 3 > D ? D : i + 3;
        e[i] = V[i] - (c[hi] - c[lo]) / (double)(hi - lo);
        f[2 * D + 61 + i] = e[i]; /* 189 + i */
    }
    double mean = 0, var = 0, amd = 0, mxd = 0, mxd2 = 0, ame = 0, mxe = 0, em = 0, es = 0;
    for (int i = 0; i < D; i++) mean += V[i];
    mean /= D;
    for (int i = 0; i < D; i++) var += (V[i] - mean) * (V[i] - mean);
    var /= D;
    for (int i = 0; i < D - 1; i++) {
        double a = fabs(f[D + i]);
        amd += a; if (a > mxd) mxd = a;
    }
    amd /= D - 1;
    for (int i = 0; i < D - 2; i++) { double a = fabs(f[2 * D - 1 + i]); if (a > mxd2) mxd2 = a; }
    for (int i = 0; i < D; i++) { double a = fabs(e[i]); ame += a; if (a > mxe) mxe = a; em += e[i]; }
    ame /= D; em /= D;
    for (int i = 0; i < D; i++) es += (e[i] - em) * (e[i] - em);
    es = sqrt(es / D);
    f[253] = mean;         f[254] = sqrt(var); f[255] = mxd;  f[256] = amd;
    f[257] = mxd2;         f[258] = mxe;       f[259] = ame;  f[260] = es;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t mg, Fi, Hi, Ci;
    memcpy(&mg, wb, 4); memcpy(&Fi, wb + 4, 4); memcpy(&Hi, wb + 8, 4); memcpy(&Ci, wb + 12, 4);
    if (mg != 0x414E4F44) { fprintf(stderr, "bad magic\n"); return 3; }
    long F = Fi, H = Hi, C = Ci;
    if (F != F_RAW || H < 1 || H > 4096 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2 * F + F * H + H + H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *inv = mu + F, *W1 = inv + F,
                *b1 = W1 + F * H, *W2 = b1 + H, *b2 = W2 + H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * F);
    double *a = malloc(sizeof(double) * H);
    double *s = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        for (long h = 0; h < H; h++) {
            double acc = b1[h];
            for (long j = 0; j < F; j++) acc += (f[j] - (double)mu[j]) * (double)inv[j] * (double)W1[j * H + h];
            a[h] = acc > 0.0 ? acc : 0.0;
        }
        for (long cc = 0; cc < C; cc++) {
            double acc = b2[cc];
            for (long h = 0; h < H; h++) acc += a[h] * (double)W2[h * C + cc];
            s[cc] = acc;
        }
        unsigned char best = 0;
        for (int cc = 1; cc < C; cc++) if (s[cc] > s[best]) best = (unsigned char)cc;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```