```hypothesis
Family: feat-linear — a learned linear classifier over deterministic, interpretable time-series features of the
64-sample window: raw decoded samples, first/second differences, residuals from a 7-tap moving average,
8 aggregate statistics (max |d1|, max |d2|, max |resid|, resid range, endpoint mean shift, resid std, half-window
stds), and 9 log-spectral features (8 band-power ratios + log total power of the mean-removed window).
Why: injected anomalies are large (±8 sd spike, +6 sd level shift, frequency change), so a few smooth features
separate them far better than 256-way byte lookup tables (label-linear), which must learn the shape blindly.
Training is plain multinomial logistic regression (Adam, zero init, fully deterministic, no RNG); a scalar
decision offset is tuned only on the last 20% of train.in and folded into the bias, improving accuracy at 10%
positive rate. Result that would show failure: dev accuracy at or below label-linear / majority (≈0.90), or no
gain from the tuned offset, meaning the features do not capture the injected anomaly types.
Cost: ~O(64*32) DFT + O(64) filters per item in C — comparable to or cheaper than the 64×W table dot product.
```

```python
"""Feature-linear family for the anomaly label task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features per 64-byte window (decoded v = b*8/255 - 4): raw v (64), d1 (63), d2 (62), residual from centered
7-tap moving average (64), 8 aggregates, 9 spectral features (8 band-power ratios + log total power).
Multinomial logistic regression, Adam, zero init, L2 1e-3, 1000 full-batch steps. A scalar offset for class 1
is tuned on the last 20% of train.in (file order) only and folded into the bias.
Weights format: int32 magic 0x46544C31, F, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x46544C31
ITERS, LR, L2 = 1000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = np.asarray(X, np.float64)
    n, d = X.shape
    v = X * (8.0 / 255.0) - 4.0
    d1 = np.diff(v, axis=1)
    d2 = np.diff(d1, axis=1)
    pad = np.concatenate([np.repeat(v[:, :1], 3, 1), v, np.repeat(v[:, -1:], 3, 1)], axis=1)
    ma = (pad[:, :-6] + pad[:, 1:-5] + pad[:, 2:-4] + pad[:, 3:-3]
          + pad[:, 4:-2] + pad[:, 5:-1] + pad[:, 6:]) / 7.0
    r = v - ma
    g = np.stack([
        np.abs(d1).max(1), np.abs(d2).max(1), np.abs(r).max(1),
        r.max(1) - r.min(1),
        v[:, -8:].mean(1) - v[:, :8].mean(1),
        r.std(1), v[:, :d // 2].std(1), v[:, d // 2:].std(1),
    ], 1)
    V = v - v.mean(1, keepdims=True)
    P = np.abs(np.fft.rfft(V, axis=1)) ** 2
    tot = P[:, 1:].sum(1, keepdims=True) + 1e-12
    band = P[:, 1:].reshape(n, 8, 4).sum(2) / tot
    spec = np.concatenate([np.log(tot), band], 1)
    return np.concatenate([v, d1, d2, r, g, spec], 1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F_all = feats(X)
    mu = F_all.mean(0)
    sd = F_all.std(0)
    sd[sd == 0] = 1.0
    Z = ((F_all - mu) / sd).astype(np.float64)
    n, F = Z.shape
    C = card["classes"]
    W = np.zeros((F, C))
    b = np.zeros(C)
    Y1 = np.eye(C)[y]
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    for t in range(1, ITERS + 1):
        s = Z @ W + b
        s -= s.max(1, keepdims=True)
        P = np.exp(s)
        P /= P.sum(1, keepdims=True)
        G = (P - Y1) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
        mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    if C == 2:  # tune decision offset on tuning split only (last 20% of train.in, file order)
        ntr = n - n // 5
        Zt, yt = Z[ntr:], y[ntr:]
        s = Zt @ W + b
        s -= s.max(1, keepdims=True)
        P = np.exp(s)
        p1 = (P / P.sum(1, keepdims=True))[:, 1]
        best_o, best_acc = 0.0, -1.0
        for o in np.linspace(-1.0, 1.0, 401):
            acc = ((p1 + o >= 0.5) == (yt == 1)).mean()
            if acc > best_acc:
                best_acc, best_o = acc, float(o)
        b[1] += best_o
    out = (struct.pack("<3i", MAGIC, F, C)
           + mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
           + W.astype("<f4").tobytes() + b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Feature-linear family: ./infer weights.bin in.rec N
 * Recomputes the same features as train.py in double precision, then applies the stored
 * standardized linear model. Output: one byte per record, the argmax class (first max wins).
 * Format: int32 magic 0x46544C31, F, C; float32 mu[F], sd[F], W[F][C], b[C]. F must be 270. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NFEAT 270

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

static double cs_[32][D], sn_[32][D];

static void tables(void) {
    for (int k = 1; k <= 32; k++)
        for (int j = 0; j < D; j++) {
            double a = 2.0 * M_PI * k * j / D;
            cs_[k - 1][j] = cos(a); sn_[k - 1][j] = sin(a);
        }
}

static double pstd(const double *x, int lo, int hi) {
    double m = 0.0, s = 0.0;
    for (int i = lo; i < hi; i++) m += x[i];
    m /= (hi - lo);
    for (int i = lo; i < hi; i++) { double d = x[i] - m; s += d * d; }
    return sqrt(s / (hi - lo));
}

static void features(const unsigned char *b, double *ft) {
    double v[D], d1[D - 1], d2[D - 2], r[D], g[8], V[D];
    for (int j = 0; j < D; j++) v[j] = b[j] * (8.0 / 255.0) - 4.0;
    for (int j = 0; j < D - 1; j++) d1[j] = v[j + 1] - v[j];
    for (int j = 0; j < D - 2; j++) d2[j] = d1[j + 1] - d1[j];
    for (int j = 0; j < D; j++) {
        double s = 0.0;
        for (int t = -3; t <= 3; t++) {
            int i = j + t; if (i < 0) i = 0; if (i > D - 1) i = D - 1;
            s += v[i];
        }
        r[j] = v[j] - s / 7.0;
    }
    double a1 = 0, a2 = 0, ar = 0, rmax = -1e30, rmin = 1e30, ep = 0.0;
    for (int j = 0; j < D - 1; j++) if (fabs(d1[j]) > a1) a1 = fabs(d1[j]);
    for (int j = 0; j < D - 2; j++) if (fabs(d2[j]) > a2) a2 = fabs(d2[j]);
    for (int j = 0; j < D; j++) {
        if (fabs(r[j]) > ar) ar = fabs(r[j]);
        if (r[j] > rmax) rmax = r[j];
        if (r[j] < rmin) rmin = r[j];
    }
    for (int j = D - 8; j < D; j++) ep += v[j];
    for (int j = 0; j < 8; j++) ep -= v[j];
    ep /= 8.0;
    g[0] = a1; g[1] = a2; g[2] = ar; g[3] = rmax - rmin; g[4] = ep;
    g[5] = pstd(r, 0, D); g[6] = pstd(v, 0, D / 2); g[7] = pstd(v, D / 2, D);
    double m = 0.0;
    for (int j = 0; j < D; j++) { m += v[j]; }
    m /= D;
    for (int j = 0; j < D; j++) V[j] = v[j] - m;
    double band[8] = {0, 0, 0, 0, 0, 0, 0, 0}, tot = 0.0;
    for (int k = 1; k <= 32; k++) {
        double re = 0.0, im = 0.0;
        for (int j = 0; j < D; j++) { re += V[j] * cs_[k - 1][j]; im += V[j] * sn_[k - 1][j]; }
        double p = re * re + im * im;
        band[(k - 1) / 4] += p;
        tot += p;
    }
    tot += 1e-12;
    int f = 0;
    for (int j = 0; j < D; j++) ft[f++] = v[j];
    for (int j = 0; j < D - 1; j++) ft[f++] = d1[j];
    for (int j = 0; j < D - 2; j++) ft[f++] = d2[j];
    for (int j = 0; j < D; j++) ft[f++] = r[j];
    for (int j = 0; j < 8; j++) ft[f++] = g[j];
    ft[f++] = log(tot);
    for (int j = 0; j < 8; j++) ft[f++] = band[j] / tot;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F, C;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (magic != 0x46544C31 || C < 1 || C > 256 || F != NFEAT ||
        nw != 12L + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double ft[NFEAT], sc[256];
    tables();
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, ft);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int f = 0; f < F; f++)
                s += (ft[f] - (double)mu[f]) / (double)sd[f] * (double)W[(long)f * C + c];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```