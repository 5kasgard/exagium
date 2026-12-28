```hypothesis
Family: label-anofeat — a hand-crafted signal-feature MLP for anomaly windows.
The three injected anomaly types (point spike, level shift, frequency change) are each nearly
linearly separable in cheap time-domain/spectral statistics: max |z|-like deviation and MAD ratio
(spike), left/right mean differences over several split points (level shift), and half-window
Goertzel amplitude ratios plus diff-energy asymmetries (frequency change). A 24-feature standardized
input fed to a tiny ReLU MLP (H=8) should beat the 64*256*2 raw-byte table of label-linear, which
must waste capacity learning these statistics implicitly. A decision threshold tuned on the card's
tuning split exploits the 10% class imbalance. Failure signature: dev accuracy at or below
label-linear / majority (~0.895-0.91), which would mean the features miss the injected patterns.
Cost: ~64 sorting/accumulation passes + a 24x8x2 MLP per item, far fewer memory accesses than the
byte-table dot product.
```

```python
"""label-anofeat: hand-crafted anomaly features + small ReLU MLP for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (24, float64): window mean/std; |d1| max/mean/std; |d2| max/mean; max |y-mean|,
max |y-median|, max|y-median|/MAD; |mean(left)-mean(right)| at splits 16/32/48; ||d1| left-|d1| right|
at the same splits; log Goertzel amplitude (k=1..4, full window); log amplitude ratio halves (k=1..4).
Hyperparameters (H, lr, epochs) are fixed; the decision threshold is chosen on the card's tuning
split (last 20% of train rows, file order) and the final model is trained on all of train.
Weights format: int32 magic 0x31574641, F, H, 0; then float64: thr, mu[F], sd[F],
W1[F*H], b1[H], W2[H*2], b2[2]. Score = s1 - s0; predict 1 iff score >= thr."""
import json, math, struct, sys

import numpy as np

H = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 300
F = 24
SPLITS = (16, 32, 48)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def _amps(Y, idx):
    m = len(idx)
    out = []
    for k in range(1, 5):
        c = np.cos(2.0 * np.pi * k * idx / m)
        s = np.sin(2.0 * np.pi * k * idx / m)
        out.append(2.0 / m * np.hypot((Y[:, idx] * c).sum(1), (Y[:, idx] * s).sum(1)))
    return out


def feats(X):
    Y = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = len(Y)
    Fx = np.zeros((n, F))
    d1 = np.diff(Y, axis=1)
    d2 = np.diff(Y, 2, axis=1)
    mu = Y.mean(1)
    Fx[:, 0] = mu
    Fx[:, 1] = Y.std(1)
    Fx[:, 2] = np.abs(d1).max(1)
    Fx[:, 3] = np.abs(d1).mean(1)
    Fx[:, 4] = d1.std(1)
    Fx[:, 5] = np.abs(d2).max(1)
    Fx[:, 6] = np.abs(d2).mean(1)
    Fx[:, 7] = np.abs(Y - mu[:, None]).max(1)
    med = np.median(Y, axis=1, keepdims=True)
    Fx[:, 8] = np.abs(Y - med).max(1)
    mad = np.median(np.abs(Y - med), axis=1, keepdims=True)
    Fx[:, 9] = Fx[:, 8] / (mad + 1e-6)
    for i, s in enumerate(SPLITS):
        Fx[:, 10 + i] = np.abs(Y[:, :s].mean(1) - Y[:, s:].mean(1))
    for i, s in enumerate(SPLITS):
        L = np.abs(d1[:, :s - 1]).mean(1)
        R = np.abs(d1[:, s:]).mean(1)
        Fx[:, 13 + i] = np.abs(L - R)
    Af = _amps(Y, np.arange(64))
    A1 = _amps(Y, np.arange(32))
    A2 = _amps(Y, np.arange(32, 64))
    for k in range(4):
        Fx[:, 16 + k] = np.log(Af[k] + 1e-9)
        Fx[:, 20 + k] = np.log((A1[k] + 1e-9) / (A2[k] + 1e-9))
    return Fx


def fit(Z, y, seed):
    rng = np.random.default_rng(seed)
    n, k = Z.shape
    C = 2
    W1 = rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)
    b1 = np.zeros(H)
    W2 = rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)
    b2 = np.zeros(C)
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
            g = P / len(yy)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return params


def scores(params, Z):
    W1, b1, W2, b2 = params
    h = np.maximum(Z @ W1 + b1, 0)
    S = h @ W2 + b2
    return S[:, 1] - S[:, 0]


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    cut = n - n // 5  # tuning split: last 20%, file order

    Ft = feats(X[:cut])
    mu = Ft.mean(0); sd = Ft.std(0); sd[sd < 1e-12] = 1.0
    params_a = fit((Ft - mu) / sd, y[:cut], SEED)
    sc = scores(params_a, (feats(X[cut:]) - mu) / sd)
    yt = (y[cut:] == 1)
    best_acc, thr = -1.0, 0.0
    for t in np.unique(sc):
        acc = float(((sc >= t) == yt).mean())
        if acc > best_acc + 1e-15:
            best_acc, thr = acc, float(t)

    Fall = feats(X)
    mu = Fall.mean(0); sd = Fall.std(0); sd[sd < 1e-12] = 1.0
    W1, b1, W2, b2 = fit((Fall - mu) / sd, y, SEED)

    out = struct.pack("<4i", 0x31574641, F, H, 0)
    out += np.array([thr], dtype="<f8").tobytes()
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W1.astype("<f8").tobytes() + b1.astype("<f8").tobytes()
    out += W2.astype("<f8").tobytes() + b2.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Reads 64-byte records, computes the same 24 features as train.py (float64), runs the
 * stored MLP, and writes one byte: 1 iff score = s1 - s0 >= thr.
 * Weights: int32 magic 0x31574641, F, H, 0; float64 thr, mu[F], sd[F], W1[F*H], b1[H], W2[H*2], b2[2]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

static double median_of(double *v, int n) { /* v is a scratch buffer, gets sorted */
    qsort(v, n, sizeof(double), cmp_dbl);
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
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

static double C64[4][64], S64[4][64], C32[4][32], S32[4][32];

static void build_tables(void) {
    for (int k = 1; k <= 4; k++)
        for (int j = 0; j < 64; j++) {
            double a = 2.0 * M_PI * k * j / 64.0;
            C64[k - 1][j] = cos(a); S64[k - 1][j] = sin(a);
        }
    for (int k = 1; k <= 4; k++)
        for (int j = 0; j < 32; j++) {
            double a = 2.0 * M_PI * k * j / 32.0;
            C32[k - 1][j] = cos(a); S32[k - 1][j] = sin(a);
        }
}

/* amplitude of y[off..off+m-1] at harmonic k (1-based) using the m-point table */
static double amp(const double *y, int off, int m, int k) {
    const double *C = (m == 64 ? C64 : C32)[k - 1], *S = (m == 64 ? S64 : S32)[k - 1];
    double sc = 0.0, ss = 0.0;
    for (int j = 0; j < m; j++) { sc += y[off + j] * C[j]; ss += y[off + j] * S[j]; }
    return 2.0 / m * sqrt(sc * sc + ss * ss);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    build_tables();
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F, H, pad;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&H, wb + 8, 4); memcpy(&pad, wb + 12, 4);
    if (magic != 0x31574641 || F < 1 || F > 4096 || H < 1 || H > 1024) { fprintf(stderr, "bad weights\n"); return 3; }
    double expected = 16.0 + 8.0 * (1.0 + 2.0 * (double)F + (double)F * H + 3.0 * H + 2.0);
    if ((double)nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *W = (const double *)(wb + 16);
    double thr = W[0];
    const double *mu = W + 1, *sd = mu + F, *W1 = sd + F, *b1 = W1 + (long)F * H;
    const double *W2 = b1 + H, *b2 = W2 + (long)H * 2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double y[64], d1[63], d2[62], f[24], scratch[64], h[1024];
    unsigned char out1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) y[j] = xi[j] * (8.0 / 255.0) - 4.0;
        for (int j = 0; j < 63; j++) d1[j] = y[j + 1] - y[j];
        for (int j = 0; j < 62; j++) d2[j] = y[j + 2] - 2.0 * y[j + 1] + y[j];
        double mean = 0.0; for (int j = 0; j < 64; j++) mean += y[j]; mean /= 64.0;
        double var = 0.0; for (int j = 0; j < 64; j++) var += (y[j] - mean) * (y[j] - mean); var /= 64.0;
        double m1 = 0.0, m2 = 0.0;
        for (int j = 0; j < 63; j++) { double a = fabs(d1[j]); m1 += a; m2 += d1[j] * d1[j]; }
        double ad1max = 0.0, ad2max = 0.0, ad2sum = 0.0;
        for (int j = 0; j < 63; j++) if (fabs(d1[j]) > ad1max) ad1max = fabs(d1[j]);
        for (int j = 0; j < 62; j++) { double a = fabs(d2[j]); if (a > ad2max) ad2max = a; ad2sum += a; }
        double devm = 0.0;
        for (int j = 0; j < 64; j++) { double a = fabs(y[j] - mean); if (a > devm) devm = a; }
        memcpy(scratch, y, sizeof(y));
        double med = median_of(scratch, 64);
        double devmed = 0.0;
        for (int j = 0; j < 64; j++) { double a = fabs(y[j] - med); if (a > devmed) devmed = a; scratch[j] = a; }
        double mad = median_of(scratch, 64);
        f[0] = mean; f[1] = sqrt(var);
        f[2] = ad1max; f[3] = m1 / 63.0; f[4] = sqrt(m2 / 63.0 - (m1 / 63.0) * (m1 / 63.0));
        if (f[4] < 0.0) f[4] = 0.0;
        f[5] = ad2max; f[6] = ad2sum / 62.0;
        f[7] = devm; f[8] = devmed; f[9] = devmed / (mad + 1e-6);
        int splits[3] = {16, 32, 48};
        for (int si = 0; si < 3; si++) {
            int s = splits[si];
            double lm = 0.0, rm = 0.0;
            for (int j = 0; j < s; j++) lm += y[j];
            for (int j = s; j < 64; j++) rm += y[j];
            f[10 + si] = fabs(lm / s - rm / (64 - s));
            double la = 0.0, ra = 0.0;
            for (int j = 0; j < s - 1; j++) la += fabs(d1[j]);
            for (int j = s; j < 63; j++) ra += fabs(d1[j]);
            f[13 + si] = fabs(la / (s - 1) - ra / (63 - s));
        }
        for (int kk = 1; kk <= 4; kk++) {
            double a = amp(y, 0, 64, kk);
            double a1 = amp(y, 0, 32, kk), a2 = amp(y, 32, 32, kk);
            f[15 + kk] = log(a + 1e-9);
            f[19 + kk] = log((a1 + 1e-9) / (a2 + 1e-9));
        }
        double best = -1e300;
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < F; j++) a += (f[j] - mu[j]) / sd[j] * W1[(long)j * H + u];
            h[u] = a > 0.0 ? a : 0.0;
        }
        double s0 = b2[0], s1 = b2[1];
        for (int u = 0; u < H; u++) { s0 += h[u] * W2[(long)u * 2]; s1 += h[u] * W2[(long)u * 2 + 1]; }
        (void)best;
        out1 = (s1 - s0 >= thr) ? 1 : 0;
        put_rec(stdout, &out1, 1);
    }
    return 0;
}
```