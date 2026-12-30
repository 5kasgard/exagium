```hypothesis
Family: label-anofeat-mlp — a compact, hand-engineered anomaly-feature extractor (decoded sinusoid stats: level/variance, first and second differences, linear-trend residuals, half-window and 8-block means/stds, outlier counts) feeding a small MLP (one ReLU layer, H=32), trained in numpy with Adam. The three anomaly types (spike, level shift, frequency change) each map directly onto specific features (max|residual|, block-mean jumps, half-window diff-stat changes), so a 41-dimensional representation should let a tiny classifier beat raw-pixel linear/MLP families (which scored ~0.9695) and approach the 0.988 frontier at a few thousand instructions per item. Inference recomputes the 41 features in C and does a 41x32 + 32x2 matmul, so cost stays low. Falsifier: if dev accuracy <= ~0.97 (label-linear level), the feature set is not capturing the injections better than raw bytes.
```
```python
"""Anomaly feature MLP: 41 hand-engineered features per 64-byte window -> standardize -> one ReLU
hidden layer (H) -> softmax. Deterministic (seed 1), numpy only, single process.
python3 -s -P train.py card.json train.in train.key weights.bin
weights.bin: int32 magic 0x414E4631, m, H, C; float32 mean[m], sd[m], W1[m][H], b1[H], W2[H][C], b2[C].
"""
import json, math, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 32, 1e-3, 1e-4, 64, 400000, 300
MAGIC = 0x414E4631


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0          # decode bytes to signal
    n = x.shape[0]
    t = np.arange(64, dtype=np.float64)
    xs = np.sort(x, axis=1)
    med = xs[:, 32]
    F = [x.mean(1), x.std(1), med, x.min(1), x.max(1), x.max(1) - x.min(1)]
    d1 = np.diff(x, axis=1)
    F += [d1.mean(1), d1.std(1), d1.max(1), d1.min(1), np.abs(d1).max(1)]
    d2 = np.diff(d1, axis=1)
    F += [np.abs(d2).max(1), np.abs(d2).mean(1), d2.std(1)]
    tm = t.mean()
    tv = ((t - tm) ** 2).sum()
    xc = x - x.mean(1, keepdims=True)
    slope = (xc * (t - tm)).sum(1) / tv
    r = x - (x.mean(1, keepdims=True) + slope[:, None] * (t - tm))
    F += [np.abs(r).max(1), np.abs(r).mean(1), r.std(1), slope]
    h1, h2 = x[:, :32], x[:, 32:]
    F += [h1.mean(1), h2.mean(1), h2.mean(1) - h1.mean(1), h1.std(1), h2.std(1)]
    for b in range(8):
        F.append(x[:, b * 8:(b + 1) * 8].mean(1))
    for b in range(8):
        F.append(x[:, b * 8:(b + 1) * 8].std(1))
    sd = x.std(1, keepdims=True) + 1e-9
    F.append((np.abs(x - med[:, None]) > 2.5 * sd).sum(1).astype(np.float64))
    F.append(np.abs(x - med[:, None]).max(1))
    return np.stack(F, axis=1)                               # (n, 41)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    n, m = F.shape
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-6] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    rng = np.random.default_rng(SEED)
    lim1 = math.sqrt(6.0 / (m + H))
    lim2 = math.sqrt(6.0 / (H + C))
    W1 = rng.uniform(-lim1, lim1, (m, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = rng.uniform(-lim2, lim2, (H, C)).astype(np.float32)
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
            h = np.maximum(a, 0.0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0.0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i in range(len(params)):
                p, gr = params[i], grads[i]
                mm, v = state[i]
                mm *= 0.9; mm += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (mm / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    W1, b1, W2, b2 = params
    out = struct.pack("<4i", MAGIC, m, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Anomaly feature MLP: ./infer weights.bin in.rec N
 * Recomputes the 41 engineered features from each 64-byte window (see train.py), standardizes,
 * runs one ReLU hidden layer, argmax. Output: one byte per record, the class index. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXM 64
#define MAXH 128
#define MAXC 4
#define D 64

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

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

static void compute_features(const unsigned char *bytes, double *F, int m) {
    double x[D], xs[D], d1[D - 1], d2[D - 2], t[D];
    for (int i = 0; i < D; i++) { x[i] = bytes[i] * (8.0 / 255.0) - 4.0; t[i] = i; }
    memcpy(xs, x, sizeof(xs));
    qsort(xs, D, sizeof(double), cmp_dbl);
    double med = xs[32];
    double mean = 0.0; for (int i = 0; i < D; i++) mean += x[i]; mean /= D;
    double var = 0.0; for (int i = 0; i < D; i++) var += (x[i] - mean) * (x[i] - mean);
    double std = sqrt(var / D);
    double mn = x[0], mx = x[0];
    for (int i = 1; i < D; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
    for (int i = 0; i < D - 1; i++) d1[i] = x[i + 1] - x[i];
    for (int i = 0; i < D - 2; i++) d2[i] = d1[i + 1] - d1[i];
    double d1m = 0.0; for (int i = 0; i < D - 1; i++) d1m += d1[i]; d1m /= (D - 1);
    double d1v = 0.0, d1mx = d1[0], d1mn = d1[0], d1amx = 0.0;
    for (int i = 0; i < D - 1; i++) {
        d1v += (d1[i] - d1m) * (d1[i] - d1m);
        if (d1[i] > d1mx) d1mx = d1[i];
        if (d1[i] < d1mn) d1mn = d1[i];
        if (fabs(d1[i]) > d1amx) d1amx = fabs(d1[i]);
    }
    double d1sd = sqrt(d1v / (D - 1));
    double d2amx = 0.0, d2am = 0.0, d2v = 0.0;
    for (int i = 0; i < D - 2; i++) {
        if (fabs(d2[i]) > d2amx) d2amx = fabs(d2[i]);
        d2am += fabs(d2[i]);
    }
    d2am /= (D - 2);
    for (int i = 0; i < D - 2; i++) d2v += (d2[i] - d2am) * (d2[i] - d2am);
    double d2sd = sqrt(d2v / (D - 2));
    double tm = 31.5, tv = 0.0;
    for (int i = 0; i < D; i++) tv += (t[i] - tm) * (t[i] - tm);
    double cov = 0.0;
    for (int i = 0; i < D; i++) cov += (x[i] - mean) * (t[i] - tm);
    double slope = cov / tv;
    double ramx = 0.0, ram = 0.0, rv = 0.0;
    for (int i = 0; i < D; i++) {
        double r = x[i] - (mean + slope * (t[i] - tm));
        if (fabs(r) > ramx) ramx = fabs(r);
        ram += fabs(r);
    }
    ram /= D;
    for (int i = 0; i < D; i++) {
        double r = x[i] - (mean + slope * (t[i] - tm));
        rv += r * r;
    }
    double rsd = sqrt(rv / D);
    double h1m = 0.0, h2m = 0.0, h1v = 0.0, h2v = 0.0;
    for (int i = 0; i < 32; i++) { h1m += x[i]; h2m += x[i + 32]; }
    h1m /= 32.0; h2m /= 32.0;
    for (int i = 0; i < 32; i++) { h1v += (x[i] - h1m) * (x[i] - h1m); h2v += (x[i + 32] - h2m) * (x[i + 32] - h2m); }
    double h1sd = sqrt(h1v / 32.0), h2sd = sqrt(h2v / 32.0);
    int p = 0;
    double bmean[8], bstd[8];
    for (int b = 0; b < 8; b++) {
        double s = 0.0;
        for (int i = 0; i < 8; i++) s += x[b * 8 + i];
        bmean[b] = s / 8.0;
        double v = 0.0;
        for (int i = 0; i < 8; i++) v += (x[b * 8 + i] - bmean[b]) * (x[b * 8 + i] - bmean[b]);
        bstd[b] = sqrt(v / 8.0);
    }
    double thr = 2.5 * (std + 1e-9);
    int nout = 0;
    double mamed = 0.0;
    for (int i = 0; i < D; i++) {
        double a = fabs(x[i] - med);
        if (a > mamed) mamed = a;
        if (a > thr) nout++;
    }
    F[p++] = mean; F[p++] = std; F[p++] = med; F[p++] = mn; F[p++] = mx; F[p++] = mx - mn;
    F[p++] = d1m; F[p++] = d1sd; F[p++] = d1mx; F[p++] = d1mn; F[p++] = d1amx;
    F[p++] = d2amx; F[p++] = d2am; F[p++] = d2sd;
    F[p++] = ramx; F[p++] = ram; F[p++] = rsd; F[p++] = slope;
    F[p++] = h1m; F[p++] = h2m; F[p++] = h2m - h1m; F[p++] = h1sd; F[p++] = h2sd;
    for (int b = 0; b < 8; b++) F[p++] = bmean[b];
    for (int b = 0; b < 8; b++) F[p++] = bstd[b];
    F[p++] = (double)nout; F[p++] = mamed;
    (void)m;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4];
    memcpy(hd, wb, 16);
    if (hd[0] != 0x414E4631) { fprintf(stderr, "bad magic\n"); return 3; }
    int m = hd[1], H = hd[2], C = hd[3];
    if (m < 1 || m > MAXM || H < 1 || H > MAXH || C < 1 || C > MAXC ||
        nw != 16 + 4L * (2L * m + (long)m * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + m;
    const float *W1 = sd + m;
    const float *b1 = W1 + (long)m * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *xb = N ? slurp(argv[2], &nx) : NULL;
    double F[MAXM], hbuf[MAXH], s[MAXC];
    unsigned char label;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(xb, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        compute_features(xi, F, m);
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < m; j++) {
                double z = (F[j] - (double)mu[j]) / ((double)sd[j] > 0 ? (double)sd[j] : 1.0);
                a += z * (double)W1[(long)j * H + u];
            }
            hbuf[u] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < C; c++) {
            double v = b2[c];
            for (int u = 0; u < H; u++) v += hbuf[u] * (double)W2[(long)u * C + c];
            s[c] = v;
        }
        int best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = c;
        label = (unsigned char)best;
        put_rec(stdout, &label, 1);
    }
    return 0;
}
```