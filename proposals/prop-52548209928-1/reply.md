```hypothesis
Family: featres-mlp — a fixed, hand-designed "sinusoid-fit residual" feature set (top-10 DCT coefficients,
residual statistics after removing the best-fit 3-term sinusoid, half-window mean shift, quarter-block
deviation, residual autocorrelation lags 1-4, first-difference stats, spike-count fraction) fed to one
small ReLU hidden layer (H=24). All three injected anomaly types leave characteristic traces: spikes in
max |residual|, level shifts in the half-window mean difference, frequency changes in higher DCT bins and
residual autocorrelation — so ~26 features should separate classes almost linearly, unlike raw-byte
models that must learn sinusoid invariance from scratch. It should beat label-linear on accuracy while
staying near the cheap end of the front (features cost ~1k double mults/item + 26x24 table lookups).
Failure signature: dev accuracy at or below label-linear despite the residual features, meaning the
anomaly signatures are not captured by these statistics and richer temporal models are required.
```

```python
"""featres-mlp: sinusoid-fit residual features + one ReLU layer for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features (float64, identical formula in infer.c): x[i] = b*(8/255)-4.
  F[0..9]   dct[k] = (2/64) * sum_i x[i]*cos(pi*(2i+1)k/128), k=1..10
  F[10..14] r = x - sum_{k=1..3} dct[k]*cos(...): mean(r), rms(r), max|r|, mean|r|, 2nd max |r|
  F[15]     mean(x[32:64]) - mean(x[0:32])
  F[16]     max over 4 quarters |mean(quarter) - mean(x)|
  F[17..20] autocorr of r at lags 1..4
  F[21..24] mean(x), max(x)-min(x), mean |x[i]-x[i-1]|, max |x[i]-x[i-1]|
  F[25]     fraction of |r| > 3*rms + 1e-6
Standardized by train mean/std, then H=24 ReLU hidden layer, softmax, Adam.
Weights format: int32 magic 0x41464D31 ('AFM1'), D, H, C; float32 mu[D], invsd[D],
W1[D*H] row-major, b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

D, H = 26, 24
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 200


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    Xf = (X.astype(np.float64)) * (8.0 / 255.0) - 4.0
    n = Xf.shape[0]
    i = np.arange(64)
    CT = np.cos(np.pi * (2 * i + 1)[None, :] * np.arange(1, 11)[:, None] / 128.0)  # (10,64)
    dct = (2.0 / 64.0) * (Xf @ CT.T)                                               # (n,10)
    r = Xf - dct[:, :3] @ CT[:3]                                                   # (n,64)
    F = np.empty((n, D), np.float64)
    F[:, :10] = dct
    F[:, 10] = r.mean(1)
    F[:, 11] = np.sqrt((r * r).mean(1))
    ar = np.sort(np.abs(r), axis=1)
    F[:, 12] = ar[:, -1]
    F[:, 13] = np.abs(r).mean(1)
    F[:, 14] = ar[:, -2]
    F[:, 15] = Xf[:, 32:].mean(1) - Xf[:, :32].mean(1)
    q = Xf.reshape(n, 4, 16)
    F[:, 16] = np.abs(q.mean(2) - Xf.mean(1)[:, None]).max(1)
    for L in range(1, 5):
        F[:, 16 + L] = (r[:, :-L] * r[:, L:]).mean(1)
    F[:, 21] = Xf.mean(1)
    F[:, 22] = Xf.max(1) - Xf.min(1)
    dx = np.abs(np.diff(Xf, axis=1))
    F[:, 23] = dx.mean(1)
    F[:, 24] = dx.max(1)
    thr = 3.0 * F[:, 11] + 1e-6
    F[:, 25] = (np.abs(r) > thr[:, None]).sum(1) / 64.0
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    inv = (1.0 / sd).astype(np.float32)
    Z = ((F - mu) / sd).astype(np.float32)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / D)).astype(np.float32)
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

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            a = z @ W1 + b1
            h = np.maximum(a, 0)
            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for j, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[j]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x41464D31, D, H, C)
    out += np.asarray(mu, np.float32).astype("<f4").tobytes()
    out += inv.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* featres-mlp inference: ./infer weights.bin in.rec N
 * Reads the AFM1 weights written by train.py (see format there), recomputes the same 26
 * features per 64-byte record in double, then runs the ReLU layer and argmax. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 26
#define MAXH 256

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

static double CT[10][64];

static void init_ct(void) {
    for (int k = 0; k < 10; k++)
        for (int i = 0; i < 64; i++)
            CT[k][i] = cos(M_PI * (2.0 * i + 1.0) * (k + 1) / 128.0);
}

static void features(const unsigned char *b, double *F) {
    double x[64], r[64];
    for (int i = 0; i < 64; i++) x[i] = b[i] * (8.0 / 255.0) - 4.0;
    double d[10];
    for (int k = 0; k < 10; k++) {
        double s = 0;
        for (int i = 0; i < 64; i++) s += x[i] * CT[k][i];
        d[k] = 2.0 * s / 64.0;
        F[k] = d[k];
    }
    for (int i = 0; i < 64; i++)
        r[i] = x[i] - (d[0] * CT[0][i] + d[1] * CT[1][i] + d[2] * CT[2][i]);
    double rmean = 0, sr2 = 0, sar = 0, top1 = 0, top2 = 0;
    for (int i = 0; i < 64; i++) {
        double a = fabs(r[i]);
        rmean += r[i]; sr2 += r[i] * r[i]; sar += a;
        if (a > top1) { top2 = top1; top1 = a; } else if (a > top2) top2 = a;
    }
    F[10] = rmean / 64.0;
    F[11] = sqrt(sr2 / 64.0);
    F[12] = top1;
    F[13] = sar / 64.0;
    F[14] = top2;
    double m1 = 0, m2 = 0;
    for (int i = 0; i < 32; i++) { m1 += x[i]; m2 += x[32 + i]; }
    F[15] = m2 / 32.0 - m1 / 32.0;
    double mean = 0;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0;
    double qmax = 0;
    for (int q = 0; q < 4; q++) {
        double s = 0;
        for (int i = 0; i < 16; i++) s += x[q * 16 + i];
        double e = fabs(s / 16.0 - mean);
        if (e > qmax) qmax = e;
    }
    F[16] = qmax;
    for (int L = 1; L <= 4; L++) {
        double s = 0;
        for (int i = 0; i < 64 - L; i++) s += r[i] * r[i + L];
        F[16 + L] = s / (64 - L);
    }
    double mn = x[0], mx = x[0], dmean = 0, dmax = 0;
    for (int i = 0; i < 64; i++) {
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
    }
    for (int i = 1; i < 64; i++) {
        double a = fabs(x[i] - x[i - 1]);
        dmean += a;
        if (a > dmax) dmax = a;
    }
    F[21] = mean;
    F[22] = mx - mn;
    F[23] = dmean / 63.0;
    F[24] = dmax;
    double thr = 3.0 * F[11] + 1e-6;
    long cnt = 0;
    for (int i = 0; i < 64; i++) if (fabs(r[i]) > thr) cnt++;
    F[25] = (double)cnt / 64.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    init_ct();
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x41464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int dd = hd[1], Hh = hd[2], C = hd[3];
    if (dd != D || C < 1 || C > 256 || Hh < 1 || Hh > MAXH ||
        nw != 16 + 4L * (2L * D + (long)D * Hh + Hh + (long)Hh * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *inv = mu + D, *W1 = inv + D;
    const float *b1 = W1 + (long)D * Hh, *W2 = b1 + Hh, *b2 = W2 + (long)Hh * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[D], z[D];
    float h[MAXH], s[256];
    unsigned char ob[1];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, F);
        for (int j = 0; j < D; j++) z[j] = (F[j] - mu[j]) * inv[j];
        for (int u = 0; u < Hh; u++) {
            double a = b1[u];
            for (int j = 0; j < D; j++) a += z[j] * W1[(long)j * Hh + u];
            h[u] = a > 0.0 ? (float)a : 0.0f;
        }
        int best = 0;
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int u = 0; u < Hh; u++) {
            float hv = h[u];
            if (hv != 0.0f)
                for (int c = 0; c < C; c++) s[c] += hv * W2[(long)u * C + c];
        }
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = c;
        ob[0] = (unsigned char)best;
        put_rec(stdout, ob, 1);
    }
    return 0;
}
```