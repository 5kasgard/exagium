```hypothesis
Family: label-featnet — a handcrafted anomaly-feature network. Instead of raw bytes, train.py maps each 64-sample window (unquantized via b*(8/255)-4) to ~24 deterministic scalar features targeting the three injected anomaly types: spike (max residual from 3-point midpoint, max |diff|, max rolling std, kurtosis), level shift (half-mean gap, half-std gap, half mean|diff| gap), frequency change (half-wise sign-change counts and lag-1 products, which shift when local frequency changes). A standardized 24→32→2 ReLU MLP is trained with Adam. Cost per item is a few thousand instructions (two passes over 64 samples plus a 24x32 matmul), far below label-linear's per-byte tables and the 493k of feat-mlp, while feature level-setters should beat the raw-linear floor (0.9595) and approach anomfeat (0.975) or better. Failure mode: if the features do not separate the anomaly types, dev accuracy will sit near the majority floor (0.895) and the family should be dropped.
```
```python
"""label-featnet: handcrafted anomaly features + small ReLU MLP for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features are computed in float64 from x = b*(8/255)-4 and mirrored exactly in infer.c.
Weights: int32 magic 0x31544146, nb (input bytes), D (features), H (hidden), C (classes);
float32 mu[D], inv_sd[D], W1[D][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x31544146


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(x):
    n = len(x)
    dx = np.diff(x)
    d2 = np.diff(x, 2)
    m = x.mean()
    v = x.std()
    r = x[1:n - 1] - (x[:n - 2] + x[2:]) / 2.0
    rs = np.array([x[i:i + 8].std() for i in range(n - 7)])
    return np.array([
        np.abs(dx).max(), np.abs(dx).mean(),
        np.abs(d2).max(), np.abs(d2).mean(),
        x.max(), x.min(), m, v,
        x[:32].mean(), x[32:].mean(),
        x[:32].std(), x[32:].std(),
        np.abs(x - m).max(),
        np.abs(r).max(), np.abs(r).mean(),
        float(np.sum(x[:32] * x[1:33] < 0)), float(np.sum(x[32:] * x[33:] < 0)),
        float(np.sum(x[:32] * x[1:33])), float(np.sum(x[32:] * x[33:])),
        np.abs(dx[:31]).mean(), np.abs(dx[32:]).mean(),
        np.mean((x - m) ** 4) / (v * v + 1e-9),
        rs.max(), rs.mean(),
    ], dtype=np.float64)


def main():
    card = json.load(open(sys.argv[1]))
    nb = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, nb)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Xf = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    F = np.stack([features(Xf[i]) for i in range(Xf.shape[0])])
    D = F.shape[1]
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-12] = 1.0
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
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                p -= LR * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)
    inv_sd = (1.0 / sd).astype(np.float32)
    out = struct.pack("<5i", MAGIC, nb, D, H, C)
    out += mu.astype("<f4").tobytes() + inv_sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-featnet: ./infer weights.bin in.rec N — features mirrored from train.py, double precision. */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

#define MAXD 64
#define MAXF 64

static int D;
static double F[MAXF];

static void compute_features(const unsigned char *b, int nb) {
    double x[MAXD];
    for (int i = 0; i < nb; i++) x[i] = (double)b[i] * (8.0 / 255.0) - 4.0;
    int n = nb;
    double dx[MAXD - 1], d2[MAXD - 2];
    for (int i = 0; i < n - 1; i++) dx[i] = x[i + 1] - x[i];
    for (int i = 0; i < n - 2; i++) d2[i] = x[i + 2] - 2.0 * x[i + 1] + x[i];
    double m = 0; for (int i = 0; i < n; i++) m += x[i]; m /= n;
    double v = 0; for (int i = 0; i < n; i++) { double e = x[i] - m; v += e * e; } v /= n;
    double sd = sqrt(v);
    double maxr = 0, sumr = 0;
    for (int i = 1; i < n - 1; i++) {
        double r = x[i] - (x[i - 1] + x[i + 1]) / 2.0;
        double ar = fabs(r); if (ar > maxr) maxr = ar; sumr += ar;
    }
    int nr = n - 2;
    double rsmax = 0, rssum = 0;
    for (int i = 0; i + 8 <= n; i++) {
        double mm = 0; for (int j = i; j < i + 8; j++) mm += x[j]; mm /= 8.0;
        double vv = 0; for (int j = i; j < i + 8; j++) { double e = x[j] - mm; vv += e * e; } vv /= 8.0;
        double s = sqrt(vv); if (s > rsmax) rsmax = s; rssum += s;
    }
    int nrs = n - 7;
    double m1 = 0, m2 = 0; for (int i = 0; i < 32; i++) m1 += x[i]; for (int i = 32; i < n; i++) m2 += x[i];
    m1 /= 32.0; m2 /= (double)(n - 32);
    double v1 = 0, v2 = 0;
    for (int i = 0; i < 32; i++) { double e = x[i] - m1; v1 += e * e; } v1 /= 32.0;
    for (int i = 32; i < n; i++) { double e = x[i] - m2; v2 += e * e; } v2 /= (double)(n - 32);
    double s1 = sqrt(v1), s2 = sqrt(v2);
    double madx1 = 0, madx2 = 0;
    for (int i = 0; i < 31; i++) madx1 += fabs(dx[i]);
    for (int i = 32; i < n - 1; i++) madx2 += fabs(dx[i]);
    madx1 /= 31.0; madx2 /= (double)(n - 33);
    int sc1 = 0, sc2 = 0; double p1 = 0, p2 = 0;
    for (int i = 0; i < 32; i++) { double pr = x[i] * x[i + 1]; if (pr < 0) sc1++; p1 += pr; }
    for (int i = 32; i < n - 1; i++) { double pr = x[i] * x[i + 1]; if (pr < 0) sc2++; p2 += pr; }
    double mx = x[0], mn = x[0], mxa = 0, k4 = 0;
    for (int i = 0; i < n; i++) {
        if (x[i] > mx) mx = x[i];
        if (x[i] < mn) mn = x[i];
        double e = fabs(x[i] - m); if (e > mxa) mxa = e;
        double e4 = (x[i] - m); e4 = e4 * e4 * e4 * e4; k4 += e4;
    }
    k4 /= n;
    double madx = 0, mad2 = 0, mxdx = 0, mxd2 = 0;
    for (int i = 0; i < n - 1; i++) { double a = fabs(dx[i]); madx += a; if (a > mxdx) mxdx = a; }
    madx /= (n - 1);
    for (int i = 0; i < n - 2; i++) { double a = fabs(d2[i]); mad2 += a; if (a > mxd2) mxd2 = a; }
    mad2 /= (n - 2);
    double f[24] = {
        mxdx, madx, mxd2, mad2,
        mx, mn, m, sd,
        m1, m2, s1, s2,
        mxa, maxr, sumr / nr,
        (double)sc1, (double)sc2, p1, p2,
        madx1, madx2,
        k4 / (v * v + 1e-9),
        rsmax, rssum / nrs
    };
    D = 24;
    for (int i = 0; i < D; i++) F[i] = f[i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x31544146) { fprintf(stderr, "bad weights\n"); return 3; }
    int nb = hd[1], df = hd[2], Hh = hd[3], C = hd[4];
    if (nb < 1 || nb > MAXD || df < 1 || df > MAXF || C < 1 || C > 256 || Hh < 1 || Hh > 4096 ||
        nw != 20 + 4L * (3L * df + (long)df * Hh + Hh + (long)Hh * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 5), *inv = mu + df;
    const float *W1 = inv + df, *b1 = W1 + (long)df * Hh, *W2 = b1 + Hh, *b2 = W2 + (long)Hh * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *h = malloc(sizeof(double) * Hh);
    double *s = malloc(sizeof(double) * C);
    unsigned char out1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != nb) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, nb); return 3; }
        compute_features(xi, nb);
        double z[MAXF];
        for (int j = 0; j < df; j++) z[j] = (F[j] - (double)mu[j]) * (double)inv[j];
        for (int u = 0; u < Hh; u++) {
            double a = (double)b1[u];
            for (int j = 0; j < df; j++) a += z[j] * (double)W1[(long)j * Hh + u];
            h[u] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < C; c++) {
            double a = (double)b2[c];
            for (int u = 0; u < Hh; u++) a += h[u] * (double)W2[(long)u * C + c];
            s[c] = a;
        }
        int best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = c;
        out1 = (unsigned char)best;
        put_rec(stdout, &out1, 1);
    }
    return 0;
}
```