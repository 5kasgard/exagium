```hypothesis
Family: feat-mlp-th — hand-crafted anomaly features + tiny ReLU MLP with a baked-in decision threshold.
Idea: the three anomaly types (spike, level shift, frequency change) are each caught by cheap deterministic
statistics of the 64 bytes: max |second difference| and top-3 residual (spike), half-mean difference and a
sliding 8-sample level shift (shift), zero-crossing asymmetry between halves and residual-energy ratio
(frequency change), plus robust deviation from the median and std. 10 features z-scored, an 8-unit ReLU
hidden layer trained with Adam, and the class-1 bias shifted so the decision threshold maximizes accuracy
on the card's tuning split (last 20% of train), then retrained on all of train. Cost per item is ~64-byte
feature scan plus a 10x8 and 8x2 matmul, so a few thousand instructions — far below label-linear's cost
with accuracy that should reach ~0.98 (feat-mlp variants already hit 0.9815-0.9860). If dev accuracy
lands near the majority floor (~0.895) or below 0.96, the feature set is failing and this family is dead.
```

```python
"""feat-mlp-th: hand-crafted anomaly features + small ReLU MLP with tuned threshold.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features (computed in float64 from the 64 bytes): spike/level/frequency statistics, z-scored.
MLP: F -> 8 ReLU -> 2. Threshold chosen on the tuning split (last 20% of train.in, file order),
baked into b2[1]. Weights file: int32 magic 'ATH1', F, H, C; float32 mu[F], sd[F],
W1[F][H], b1[H], W2[H][C], b2[C]."""
import json, struct, sys
import numpy as np

H, SEED, LR, L2, STEPS = 8, 1, 0.02, 1e-4, 4000
F = 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(b):
    x = b.astype(np.float64) / 255.0 * 8.0 - 4.0
    d1 = np.diff(x)
    d2 = x[2:] - 2.0 * x[1:-1] + x[:-2]
    a2 = np.abs(d2)
    s = np.sort(a2)[::-1]
    f1 = s[0]
    f2 = s[:3].mean()
    f3 = np.abs(d1).max()
    f4 = x[32:].mean() - x[:32].mean()
    # sliding level shift: mean of 8 vs previous 8
    c = np.concatenate([[0.0], np.cumsum(x)])
    w = np.array([c[t + 8] - c[t] for t in range(len(x) - 7)]) / 8.0
    f5 = np.abs(w[8:] - w[:-8]).max()
    sg = np.sign(d1)
    f6 = int(np.sum(sg[:-1] * sg[1:] < 0))
    var = ((x - x.mean()) ** 2).mean()
    f7 = (d2 ** 2).mean() / (var + 1e-9)
    z1 = int(np.sum(sg[:31] * sg[1:32] < 0))
    z2 = int(np.sum(sg[32:] * sg[33:] < 0))
    f8 = abs(z1 - z2)
    med = np.median(x)
    f9 = np.abs(x - med).max()
    f10 = x.std()
    return np.array([f1, f2, f3, f4, f5, f6, f7, f8, f9, f10])


def forward(Z, W1, b1, W2, b2):
    a = Z @ W1 + b1
    h = np.maximum(a, 0.0)
    return h @ W2 + b2


def train_mlp(Z, y, rng, steps):
    n, k = Z.shape
    W1 = rng.normal(0, 1, (k, H)) * np.sqrt(2.0 / k)
    b1 = np.zeros(H)
    W2 = rng.normal(0, 1, (H, 2)) * np.sqrt(2.0 / H)
    b2 = np.zeros(2)
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    for t in range(1, steps + 1):
        a = Z @ W1 + b1
        h = np.maximum(a, 0.0)
        S = h @ W2 + b2
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(n), y] -= 1.0
        G = (P / n).astype(np.float64)
        gW2 = h.T @ G + L2 * W2
        gb2 = G.sum(0)
        Gh = (G @ W2.T) * (a > 0)
        gW1 = Z.T @ Gh + L2 * W1
        gb1 = Gh.sum(0)
        grads = [gW1, gb1, gW2, gb2]
        for i, p in enumerate(params):
            m[i] = 0.9 * m[i] + 0.1 * grads[i]
            v[i] = 0.999 * v[i] + 0.001 * grads[i] ** 2
            p -= LR * (m[i] / (1 - 0.9 ** t)) / (np.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-8)
    return params


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Xall = np.array([feats(X[i]) for i in range(len(X))])
    mu, sd = Xall.mean(0), Xall.std(0)
    sd[sd == 0] = 1.0
    Z = (Xall - mu) / sd
    rng = np.random.default_rng(SEED)
    # stage 1: threshold on the tuning split (last 20% of train, file order)
    ntr = int(len(Z) * 0.8)
    p1 = train_mlp(Z[:ntr], y[:ntr], rng, STEPS)
    S1 = forward(Z[ntr:], *p1)
    e = np.exp(S1 - S1.max(1, keepdims=True))
    pr = e[:, 1] / e.sum(1)
    best_t, best_a = 0.5, -1.0
    for t in np.arange(0.05, 0.96, 0.05):
        acc = ((pr >= t).astype(np.int64) == y[ntr:]).mean()
        if acc > best_a:
            best_a, best_t = acc, float(t)
    # stage 2: train on all of train with the chosen threshold
    p2 = train_mlp(Z, y, rng, STEPS)
    W1, b1, W2, b2 = p2
    b2 = b2.copy()
    b2[1] -= np.log(best_t / (1.0 - best_t))
    out = struct.pack("<4i", 0x41544831, F, H, 2)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-mlp-th inference: ./infer weights.bin in.rec N
 * Recomputes the 10 anomaly features per 64-byte record in double precision, z-scores them,
 * runs 10->8 ReLU->2, argmax. Weights format: int32 magic 'ATH1', F, H, C; float64 mu[F], sd[F];
 * float32 W1[F][H], b1[H], W2[H][C], b2[C]. Output: one byte per record (the class). */
#include <math.h>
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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void features(const unsigned char *b, double *f) {
    double x[64], c[65];
    c[0] = 0.0;
    double sum = 0.0;
    for (int t = 0; t < 64; t++) {
        x[t] = (double)b[t] / 255.0 * 8.0 - 4.0;
        sum += x[t];
        c[t + 1] = sum;
    }
    double mean = sum / 64.0;
    double d1[63], a2[62], ss2 = 0.0, var = 0.0, srt[64];
    double max1 = 0.0, maxd1 = 0.0, t3[3] = {0, 0, 0};
    for (int t = 0; t < 63; t++) {
        d1[t] = x[t + 1] - x[t];
        if (fabs(d1[t]) > maxd1) maxd1 = fabs(d1[t]);
    }
    for (int t = 0; t < 62; t++) {
        double d = x[t + 2] - 2.0 * x[t + 1] + x[t];
        a2[t] = fabs(d);
        ss2 += d * d;
        if (a2[t] > max1) max1 = a2[t];
        for (int i = 0; i < 3; i++)
            if (a2[t] > t3[i]) { double tmp = t3[i]; t3[i] = a2[t]; a2[t] = tmp; }
    }
    for (int t = 0; t < 64; t++) { double d = x[t] - mean; var += d * d; srt[t] = x[t]; }
    var /= 64.0;
    qsort(srt, 64, sizeof(double), cmpd);
    double med = 0.5 * (srt[31] + srt[32]);
    double f4 = c[64] - 2.0 * c[32];
    f4 = (c[64] - c[32]) / 32.0 - c[32] / 32.0;
    double f5 = 0.0;
    for (int t = 8; t <= 56; t++) {
        double w1 = (c[t] - c[t - 8]) / 8.0, w2 = (c[t + 8] - c[t]) / 8.0;
        if (fabs(w2 - w1) > f5) f5 = fabs(w2 - w1);
    }
    int f6 = 0, z1 = 0, z2 = 0;
    for (int t = 0; t < 62; t++)
        if (d1[t] * d1[t + 1] < 0) { f6++; if (t < 31) z1++; else if (t >= 32) z2++; }
    double f7 = (ss2 / 62.0) / (var + 1e-9);
    double f9 = 0.0;
    for (int t = 0; t < 64; t++)
        if (fabs(x[t] - med) > f9) f9 = fabs(x[t] - med);
    double f10 = sqrt(var);
    f[0] = max1;
    f[1] = (t3[0] + t3[1] + t3[2]) / 3.0;
    f[2] = maxd1;
    f[3] = f4;
    f[4] = f5;
    f[5] = (double)f6;
    f[6] = f7;
    f[7] = (double)abs(z1 - z2);
    f[8] = f9;
    f[9] = f10;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 + 4L * (16 + 16)) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t F, H, C;
    memcpy(&F, wb, 4); memcpy(&H, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (F != 10 || H < 1 || C != 2) { fprintf(stderr, "bad weights header\n"); return 3; }
    long expect = 16 + 16L * F + 4L * (F * H + H + H * C + C);
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 16), *sd = mu + F;
    const float *W1 = (const float *)(sd + F), *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[10], h[64];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, f);
        for (int j = 0; j < F; j++) f[j] = (f[j] - mu[j]) / sd[j];
        double s0 = b2[0], s1 = b2[1];
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < F; j++) a += f[j] * W1[(long)j * H + u];
            double hv = a > 0.0 ? a : 0.0;
            h[u] = hv;
            s0 += hv * W2[(long)u * C + 0];
            s1 += hv * W2[(long)u * C + 1];
        }
        unsigned char best = s1 > s0 ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```