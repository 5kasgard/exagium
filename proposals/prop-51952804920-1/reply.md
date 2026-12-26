```hypothesis
Family: label-stat-mlp — a 23-dimensional hand-crafted signal-statistics feature vector (mean, std, quartiles, max first difference, half-window mean shift, zero crossings, lag-1 autocorrelation, normalized DFT magnitudes at bins 1..8, max deviation from median, half-window variance ratio, skew, kurtosis, >3sd count, mean abs diff, max rolling-mean-8 deviation) fed into a small class-weighted ReLU MLP.
Why: the three injected anomaly types (point spike, level shift, frequency change) are each directly captured by a few of these features (maxdiff / >3sd count for spikes; half-mean shift, rolling-mean deviation and variance ratio for level shifts; DFT-bin and zero-crossing / lag-1 changes for frequency changes), so a compact classifier on standardized features should generalize far better from 4000 noisy windows than label-linear's 64x256 raw-byte table, at a tiny per-item cost.
Disconfirming result: dev accuracy at or below label-linear (or majority), which would mean the hand-picked features miss the generator's anomaly modes and raw-byte models are preferable.
```

```python
"""label-stat-mlp: hand-crafted window statistics + small class-weighted ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features (F=23, float64, computed identically in infer.c): see feats(). Standardized with train mu/sd;
class-weighted softmax cross-entropy, Adam lr 3e-3, L2 1e-4, batch 64, 300 epochs, hidden 16.
weights.bin: int32 magic 0x53544131, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]."""
import json, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, EPOCHS = 1, 3e-3, 1e-4, 64, 300
MAGIC = 0x53544131
D = 64
F = 23


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    n, d = X.shape
    t = np.arange(d)
    m = X.mean(1)
    sd = X.std(1) + 1e-9
    dx = np.diff(X, axis=1)
    f = [m, sd, X.max(1), X.min(1), np.abs(dx).max(1),
         X[:, d // 2:].mean(1) - X[:, :d // 2].mean(1),
         (np.signbit(X[:, 1:]) != np.signbit(X[:, :-1])).sum(1).astype(np.float64)]
    xc = X - m[:, None]
    f.append((xc[:, 1:] * xc[:, :-1]).sum(1) / ((xc * xc).sum(1) + 1e-9))
    for k in range(1, 9):
        c = np.cos(2 * np.pi * k * t / d)
        s = np.sin(2 * np.pi * k * t / d)
        f.append(np.sqrt((X @ c) ** 2 + (X @ s) ** 2) / d)
    med = np.median(X, axis=1)
    f.append(np.abs(X - med[:, None]).max(1) / sd)
    v1 = X[:, :d // 2].var(1) + 1e-9
    v2 = X[:, d // 2:].var(1) + 1e-9
    f.append(v2 / v1)
    z = xc / sd[:, None]
    f.append((z ** 3).mean(1))
    f.append((z ** 4).mean(1))
    f.append((np.abs(z) > 3).sum(1).astype(np.float64))
    f.append(np.abs(dx).mean(1))
    cs = np.cumsum(np.pad(X, ((0, 0), (1, 0))), axis=1)
    rm = (cs[:, 8:] - cs[:, :-8]) / 8
    f.append(np.abs(rm - m[:, None]).max(1) / sd)
    return np.stack(f, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    B = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    X = B.astype(np.float64) * 8.0 / 255.0 - 4.0
    Z = feats(X)
    mu = Z.mean(0)
    sd = Z.std(0) + 1e-9
    Zs = ((Z - mu) / sd).astype(np.float32)
    n = len(y)
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    w = (n / (C * np.maximum(cnt, 1)))[y]
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * (6.0 / F) ** 0.5).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * (6.0 / H) ** 0.5).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, ww = Zs[idx], y[idx], w[idx]
            S = z @ W1 + b1
            h = np.maximum(S, 0)
            Sc = h @ W2 + b2
            Sc = Sc - Sc.max(1, keepdims=True)
            P = np.exp(Sc)
            P /= P.sum(1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P * ww[:, None] / ww.sum()).astype(np.float32)
            gh = (g @ W2.T) * (S > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                mo, v = state[i]
                mo *= 0.9; mo += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (mo / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, F, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += params[0].astype("<f4").tobytes() + params[1].astype("<f4").tobytes()
    out += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-stat-mlp: ./infer weights.bin in.rec N
 * Recomputes the same 23 window statistics (see train.py), standardizes with stored mu/sd,
 * runs one 16-unit ReLU layer and a linear layer, writes the argmax class byte per record.
 * Format: int32 magic 0x53544131, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define F 23
#define MAGIC 0x53544131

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void feats(const unsigned char *b, double *f) {
    double x[D], a[D];
    for (int i = 0; i < D; i++) x[i] = b[i] * 8.0 / 255.0 - 4.0;
    double m = 0; for (int i = 0; i < D; i++) m += x[i]; m /= D;
    double v = 0; for (int i = 0; i < D; i++) v += (x[i] - m) * (x[i] - m); v /= D;
    double sd = sqrt(v) + 1e-9;
    double mn = x[0], mx = x[0], maxd = 0, mad = 0;
    for (int i = 0; i < D; i++) {
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
        if (i) { double dx = x[i] - x[i - 1]; if (fabs(dx) > maxd) maxd = fabs(dx); mad += fabs(dx); }
    }
    mad /= (D - 1);
    double m1 = 0, m2 = 0, v1 = 0, v2 = 0;
    for (int i = 0; i < D / 2; i++) m1 += x[i];
    for (int i = D / 2; i < D; i++) m2 += x[i];
    for (int i = 0; i < D / 2; i++) v1 += (x[i] - m1 / (D / 2)) * (x[i] - m1 / (D / 2));
    for (int i = D / 2; i < D; i++) v2 += (x[i] - m2 / (D - D / 2)) * (x[i] - m2 / (D - D / 2));
    v1 /= (D / 2); v2 /= (D - D / 2);
    int zc = 0;
    for (int i = 1; i < D; i++) if (signbit(x[i]) != signbit(x[i - 1])) zc++;
    double ac = 0, den = 0;
    for (int i = 0; i < D - 1; i++) {
        ac += (x[i] - m) * (x[i + 1] - m);
        den += (x[i] - m) * (x[i] - m);
    }
    memcpy(a, x, sizeof(a)); qsort(a, D, sizeof(double), cmpd);
    double med = (a[D / 2 - 1] + a[D / 2]) / 2.0;
    double maxdev = 0, zk3 = 0, zk4 = 0, cnt = 0;
    for (int i = 0; i < D; i++) {
        double d = fabs(x[i] - med); if (d > maxdev) maxdev = d;
        double z = (x[i] - m) / sd;
        zk3 += z * z * z; zk4 += z * z * z * z;
        if (fabs(z) > 3) cnt += 1;
    }
    double *fp = f;
    *fp++ = m; *fp++ = sd; *fp++ = mx; *fp++ = mn; *fp++ = maxd;
    *fp++ = m2 / (D - D / 2) - m1 / (D / 2);
    *fp++ = (double)zc;
    *fp++ = ac / (den + 1e-9);
    for (int k = 1; k <= 8; k++) {
        double cs = 0, sn = 0;
        for (int i = 0; i < D; i++) {
            double ph = 2.0 * M_PI * k * i / D;
            cs += x[i] * cos(ph); sn += x[i] * sin(ph);
        }
        *fp++ = sqrt(cs * cs + sn * sn) / D;
    }
    *fp++ = maxdev / sd;
    *fp++ = (v2 + 1e-9) / (v1 + 1e-9);
    *fp++ = zk3 / D; *fp++ = zk4 / D; *fp++ = cnt; *fp++ = mad;
    double cs2 = 0, rmax = 0;
    for (int i = 0; i < 8; i++) cs2 += x[i];
    rmax = fabs(cs2 / 8 - m);
    for (int i = 8; i < D; i++) {
        cs2 += x[i] - x[i - 8];
        double r = fabs(cs2 / 8 - m);
        if (r > rmax) rmax = r;
    }
    *fp++ = rmax / sd;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t fF = hd[1], H = hd[2], C = hd[3];
    if (fF != F || H < 1 || H > 4096 || C != 2 ||
        nw != 16 + 4L * (2L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F, *W1 = sd + F,
                *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[F]; float hbuf[4096];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        feats(xi, f);
        double s[C]; for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int h = 0; h < H; h++) {
            double a = b1[h];
            for (int j = 0; j < F; j++)
                a += ((f[j] - mu[j]) / sd[j]) * W1[(long)j * H + h];
            double hv = a > 0 ? a : 0;
            hbuf[h] = (float)hv;
            for (int c = 0; c < C; c++) s[c] += hv * W2[(long)h * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```