```hypothesis
Family: label-featmlp — a small MLP over 17 hand-crafted spectral/statistical features of each 64-sample window, instead of per-byte tables.
Why: the anomalies are defined structurally — spikes (huge max|z|, max|Δ|, max|Δ²|), level shifts (half-mean difference), frequency changes (DFT energy at k>=2, residual after removing the k=1 sinusoid, autocorrelation change). Per-byte linear/MLP tables must rediscover these from raw bytes; explicit features make them directly linearly separable, so a tiny 12-unit MLP should beat label-linear accuracy at similar or lower per-item cost (a few hundred flops + one 17x12 matmul vs 64 table lookups).
Features: mean, std, half-mean diff, max|x-mean|, max|Δx|, max|Δ²x|, residual std after removing the best-fit k=1 sinusoid, high-frequency energy ratio (k=2..6 over k=1..6), lag-1 and lag-4 autocorrelation, fraction of |z|>3, and DFT magnitudes at k=1..6. All computed identically (double) in train.py and infer.c; features standardized with train statistics stored in the weights file.
Failure mode: if dev accuracy of the feature MLP does not exceed label-linear (e.g. because the per-byte tables already capture phase-aligned sinusoid structure better), the hypothesis is refuted and the family should be dropped.
```

```python
"""Feature-MLP family for the anomaly task (label-featmlp).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
17 hand-crafted structural features per 64-byte window (decoded x = b/255*8-4): mean, std, half-mean
difference, max|x-mean|, max|dx|, max|d2x|, residual std after removing the best-fit k=1 sinusoid,
high-frequency energy ratio (k=2..6 / k=1..6), lag-1 and lag-4 autocorrelation, fraction |z|>3, and
DFT magnitudes at k=1..6. Features are standardized with training statistics, then a 17 -> 12 ReLU
-> C MLP is trained with Adam (lr 3e-3, L2 1e-4, batch 64, min(100, ceil(600000/n)) epochs).
Weights format: int32 magic 0x41464531, F, H, C; float32 mu[F], invsd[F], W1[F*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

H, SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 12, 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x41464531
D, NK = 64, 6
NF = 11 + NK


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    mu = X.mean(axis=1, keepdims=True)
    xc = X - mu
    sd = X.std(axis=1, keepdims=True)
    sds = np.where(sd > 1e-12, sd, 1.0)
    t = np.arange(D) * (2.0 * math.pi / D)
    COS = np.cos(np.outer(np.arange(1, NK + 1), t))
    SIN = np.sin(np.outer(np.arange(1, NK + 1), t))
    a = (xc @ COS.T) / 32.0
    b = (xc @ SIN.T) / 32.0
    mags = np.sqrt(a * a + b * b)
    resid = xc - np.outer(a[:, 0], COS[0]) - np.outer(b[:, 0], SIN[0])
    rsd = resid.std(axis=1)
    ratio = mags[:, 1:].sum(axis=1) / (mags.sum(axis=1) + 1e-9)
    ac1 = (xc[:, 1:] * xc[:, :-1]).mean(axis=1) / (sd[:, 0] ** 2 + 1e-12)
    ac4 = (xc[:, 4:] * xc[:, :-4]).mean(axis=1) / (sd[:, 0] ** 2 + 1e-12)
    big = (np.abs(xc) > 3.0 * sds).mean(axis=1)
    half = X[:, D // 2:].mean(axis=1) - X[:, :D // 2].mean(axis=1)
    d1 = np.abs(np.diff(X, axis=1)).max(axis=1)
    d2 = np.abs(np.diff(X, 2, axis=1)).max(axis=1)
    F = np.column_stack([mu[:, 0], sd[:, 0], half, np.abs(xc).max(axis=1), d1, d2,
                         rsd, ratio, ac1, ac4, big, mags])
    return F


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    Zm, Zs = F.mean(axis=0), F.std(axis=0)
    Zs = np.where(Zs > 1e-12, Zs, 1.0)
    Z = np.clip((F - Zm) / Zs, -10.0, 10.0).astype(np.float32)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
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
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, NF, H, C)
    out += Zm.astype("<f4").tobytes() + (1.0 / Zs).astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Feature-MLP family for the anomaly task: ./infer weights.bin in.rec N
 * Computes the same 17 structural features per 64-byte window as train.py (in double),
 * standardizes with stored statistics, runs a 17 -> H ReLU -> C MLP, outputs the argmax
 * class byte. Format: int32 magic 0x41464531, F, H, C; float32 mu[F], invsd[F],
 * W1[F*H], b1[H], W2[H*C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NK 6
#define NF (11 + NK)
#define MAGIC 0x41464531

static double COS[NK][D], SIN[NK][D];

static void init_tables(void) {
    for (int k = 0; k < NK; k++)
        for (int j = 0; j < D; j++) {
            COS[k][j] = cos(2.0 * M_PI * (k + 1) * j / D);
            SIN[k][j] = sin(2.0 * M_PI * (k + 1) * j / D);
        }
}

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
    double x[D], mu = 0.0, sd = 0.0, half = 0.0;
    for (int j = 0; j < D; j++) { x[j] = xi[j] / 255.0 * 8.0 - 4.0; mu += x[j]; }
    mu /= D;
    for (int j = 0; j < D; j++) { double d = x[j] - mu; sd += d * d; }
    sd = sqrt(sd / D);
    double m1a = 0, m1b = 0, mags[NK], ac1 = 0, ac4 = 0, big = 0, maxabs = 0;
    double d1max = 0, d2max = 0, rsum = 0, hsum = 0;
    for (int k = 0; k < NK; k++) {
        double a = 0, b = 0;
        for (int j = 0; j < D; j++) { a += (x[j] - mu) * COS[k][j]; b += (x[j] - mu) * SIN[k][j]; }
        a /= 32.0; b /= 32.0;
        mags[k] = sqrt(a * a + b * b);
        if (k == 0) { m1a = a; m1b = b; }
    }
    for (int j = 0; j < D; j++) {
        double r = (x[j] - mu) - m1a * COS[0][j] - m1b * SIN[0][j];
        rsum += r * r;
        double v = fabs(x[j] - mu);
        if (v > maxabs) maxabs = v;
        if (v > 3.0 * (sd > 1e-12 ? sd : 1e-12)) big += 1.0;
        if (j >= 1) { double d1 = fabs(x[j] - x[j - 1]); if (d1 > d1max) d1max = d1; }
        if (j >= 2) { double d2 = fabs(x[j] - 2 * x[j - 1] + x[j - 2]); if (d2 > d2max) d2max = d2; }
        if (j >= 1) ac1 += (x[j] - mu) * (x[j - 1] - mu);
        if (j >= 4) ac4 += (x[j] - mu) * (x[j - 4] - mu);
        if (j < D / 2) hsum -= x[j]; else hsum += x[j];
    }
    double rsd = sqrt(rsum / D);
    double msum = 0;
    for (int k = 0; k < NK; k++) msum += mags[k];
    double ratio = msum > 0 ? (msum - mags[0]) / msum : 0.0;
    double var = sd * sd + 1e-12;
    f[0] = mu; f[1] = sd; f[2] = hsum / (D / 2); f[3] = maxabs; f[4] = d1max; f[5] = d2max;
    f[6] = rsd; f[7] = ratio; f[8] = ac1 / (D - 1) / var; f[9] = ac4 / (D - 4) / var;
    f[10] = big / D;
    for (int k = 0; k < NK; k++) f[11 + k] = mags[k];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    float *wb = (float *)slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F, H, C;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 1, 4); memcpy(&H, wb + 2, 4); memcpy(&C, wb + 3, 4);
    if (magic != MAGIC || F != NF || H < 1 || C < 1 || C > 256 ||
        nw != 16L + 4L * (2 * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = wb + 4, *invsd = mu + F, *W1 = invsd + F, *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H, *b2 = W2 + (long)H * C;
    init_tables();
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF], z[NF], h[H];
    double s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        for (int j = 0; j < F; j++) {
            double v = (f[j] - (double)mu[j]) * (double)invsd[j];
            if (v > 10.0) v = 10.0; if (v < -10.0) v = -10.0;
            z[j] = v;
        }
        for (int u = 0; u < H; u++) {
            double a = (double)b1[u];
            const float *w = W1 + (long)u;
            for (int j = 0; j < F; j++) a += z[j] * w[(long)j * H];
            h[u] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < C; c++) {
            double a = (double)b2[c];
            const float *w = W2 + c;
            for (int u = 0; u < H; u++) a += h[u] * w[(long)u * C];
            s[c] = a;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```