```hypothesis
Family "anofeat-mlp": hand-crafted anomaly features + small ReLU MLP.
The three injected anomaly types have direct statistical signatures: spikes show up in second differences and
point residuals, level shifts in split/block mean shifts, frequency changes in DFT bin magnitudes/ratios and
zero-crossing rates. A 31-feature vector (moments, diff stats, best-split shift, 8-block means, zero crossings,
Goertzel magnitudes k=1..5 with ratios) plus a 16-unit hidden layer should capture all three cheaply, unlike
raw-byte models that must learn sinusoid structure from scratch. Prior feature families (anofeat, sigfeat) hit
0.9815; this should land near that at a few thousand instructions per item (DFT via recurrence dominates cost),
beating label-linear's table accuracy at similar cost. If dev accuracy stays below ~0.96, the features miss the
generator's actual anomaly statistics and the family fails.
```

```python
"""anofeat-mlp: hand-crafted anomaly features + small ReLU MLP for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features (31): moments, diff stats, spike residual, split/block mean shifts, zero crossings,
Goertzel magnitudes k=1..5 and ratios. Weights file: int32 magic 0x41465431, F, H, C;
float32 mu[F], invsd[F], W1[F*H], b1[H], W2[H*C], b2[C]."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, math, struct, sys

import numpy as np

K_FREQ, H = 5, 16
F = 31
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 1500000, 400


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(b):
    x = np.asarray(b, dtype=np.float64) * (8.0 / 255.0) - 4.0
    n = len(x)
    mu = x.mean()
    u = x - mu
    sd = x.std()
    if sd <= 0:
        sd = 1.0
    d1 = np.diff(x)
    d2 = np.diff(x, 2)
    spike = 0.0
    for i in range(1, n - 1):
        v = abs(x[i] - 0.5 * (x[i - 1] + x[i + 1]))
        if v > spike:
            spike = v
    cs = np.cumsum(x)
    best = 0.0
    for s in range(4, n - 3):
        sh = abs(cs[s - 1] / s - (cs[-1] - cs[s - 1]) / (n - s))
        if sh > best:
            best = sh
    bl = 8
    bm = [x[i * bl:(i + 1) * bl].mean() for i in range(n // bl)]
    maxdev = max(abs(m - mu) for m in bm)
    maxjump = max(abs(bm[i + 1] - bm[i]) for i in range(len(bm) - 1))
    zc = float(np.sum(u[:-1] * u[1:] < 0))
    zc1 = float(np.sum(u[:31] * u[1:32] < 0))
    zc2 = float(np.sum(u[32:63] * u[33:] < 0))
    t = np.arange(n)
    mags = []
    for k in range(1, K_FREQ + 1):
        ang = 2.0 * math.pi * k * t / n
        re = float((x * np.cos(ang)).sum())
        im = float((x * np.sin(ang)).sum())
        mags.append(math.hypot(re, im) / (n / 2.0))
    f = [mu, sd, float(x.min()), float(x.max()), float(x.max() - x.min()),
         float(np.abs(u).mean()), float((u ** 3).mean()), float((u ** 4).mean()),
         float(d1.mean()), float(d1.std()), float(d1.max()), float(d1.min()),
         float(np.abs(d1).mean()), float(np.abs(d2).max()), spike,
         abs(float(x[:32].mean()) - float(x[32:].mean())), best, maxdev, maxjump,
         zc, abs(zc1 - zc2)]
    f += mags
    m1 = mags[0] + 1e-9
    f += [m / m1 for m in mags[1:]]
    f.append(sum(mags[2:]) / (sum(mags) + 1e-9))
    return f


def main():
    card = json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    Fm = np.array([features(X[i]) for i in range(n)], dtype=np.float64)
    mu = Fm.mean(axis=0)
    sd = Fm.std(axis=0)
    sd[sd <= 0] = 1.0
    Z = ((Fm - mu) / sd).astype(np.float32)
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
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x41465431, F, H, C)
    out += mu.astype("<f4").tobytes()
    out += (1.0 / sd).astype("<f4").tobytes()
    out += np.ascontiguousarray(W1).astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += np.ascontiguousarray(W2).astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anofeat-mlp inference: ./infer weights.bin in.rec N
 * Recomputes the 31 anomaly features per 64-byte window (mirrors train.py exactly),
 * normalizes, one ReLU hidden layer, argmax. Output: one byte per record. */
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

#define D 64
#define KF 5
#define NF 31

static double ct[KF][D], st[KF][D];

static void feat(const unsigned char *b, double *f) {
    double x[D];
    for (int i = 0; i < D; i++) x[i] = b[i] * (8.0 / 255.0) - 4.0;
    double mu = 0.0;
    for (int i = 0; i < D; i++) mu += x[i];
    mu /= D;
    double u[D], var = 0.0, au = 0.0, m3 = 0.0, m4 = 0.0;
    for (int i = 0; i < D; i++) { u[i] = x[i] - mu; var += u[i] * u[i]; au += fabs(u[i]); m3 += u[i]*u[i]*u[i]; m4 += u[i]*u[i]*u[i]*u[i]; }
    var /= D; au /= D; m3 /= D; m4 /= D;
    double sd = sqrt(var); if (sd <= 0) sd = 1.0;
    double d1[D - 1], dm = 0.0;
    for (int i = 0; i < D - 1; i++) { d1[i] = x[i + 1] - x[i]; dm += d1[i]; }
    dm /= (D - 1);
    double dv = 0.0, dmax = d1[0], dmin = d1[0], adm = 0.0;
    for (int i = 0; i < D - 1; i++) {
        dv += (d1[i] - dm) * (d1[i] - dm);
        if (d1[i] > dmax) dmax = d1[i];
        if (d1[i] < dmin) dmin = d1[i];
        adm += fabs(d1[i]);
    }
    dv /= (D - 1); adm /= (D - 1);
    double ad2max = 0.0;
    for (int i = 0; i + 2 < D; i++) { double v = fabs(x[i + 2] - 2.0 * x[i + 1] + x[i]); if (v > ad2max) ad2max = v; }
    double spike = 0.0;
    for (int i = 1; i < D - 1; i++) {
        double v = fabs(x[i] - 0.5 * (x[i - 1] + x[i + 1]));
        if (v > spike) spike = v;
    }
    double cs[D]; cs[0] = x[0];
    for (int i = 1; i < D; i++) cs[i] = cs[i - 1] + x[i];
    double best = 0.0;
    for (int s = 4; s <= D - 4; s++) {
        double sh = fabs(cs[s - 1] / s - (cs[D - 1] - cs[s - 1]) / (D - s));
        if (sh > best) best = sh;
    }
    double bm[8], bdev = 0.0, bjump = 0.0;
    for (int i = 0; i < 8; i++) {
        double s2 = 0.0;
        for (int j = 0; j < 8; j++) s2 += x[i * 8 + j];
        bm[i] = s2 / 8.0;
        if (fabs(bm[i] - mu) > bdev) bdev = fabs(bm[i] - mu);
        if (i && fabs(bm[i] - bm[i - 1]) > bjump) bjump = fabs(bm[i] - bm[i - 1]);
    }
    int zc = 0, zc1 = 0, zc2 = 0;
    for (int i = 0; i + 1 < D; i++) if (u[i] * u[i + 1] < 0) zc++;
    for (int i = 0; i + 1 < 32; i++) if (u[i] * u[i + 1] < 0) zc1++;
    for (int i = 32; i + 1 < D; i++) if (u[i] * u[i + 1] < 0) zc2++;
    double mags[KF];
    for (int k = 0; k < KF; k++) {
        double re = 0.0, im = 0.0;
        for (int i = 0; i < D; i++) { re += x[i] * ct[k][i]; im += x[i] * st[k][i]; }
        mags[k] = sqrt(re * re + im * im) / (D / 2.0);
    }
    int o = 0;
    f[o++] = mu; f[o++] = sd; f[o++] = x[0]; f[o++] = x[0]; f[o++] = 0.0;
    for (int i = 1; i < D; i++) { if (x[i] < f[2]) f[2] = x[i]; if (x[i] > f[3]) f[3] = x[i]; }
    f[4] = f[3] - f[2];
    f[o++] = au; f[o++] = m3; f[o++] = m4;
    f[o++] = dm; f[o++] = sqrt(dv); f[o++] = dmax; f[o++] = dmin; f[o++] = adm;
    f[o++] = ad2max; f[o++] = spike;
    f[o++] = fabs((cs[31] / 32.0) - ((cs[63] - cs[31]) / 32.0));
    f[o++] = best; f[o++] = bdev; f[o++] = bjump;
    f[o++] = (double)zc; f[o++] = fabs((double)(zc1 - zc2));
    double m1 = mags[0] + 1e-9, sum = 1e-9;
    for (int k = 0; k < KF; k++) { f[o++] = mags[k]; sum += mags[k]; }
    for (int k = 1; k < KF; k++) f[o++] = mags[k] / m1;
    f[o++] = (mags[2] + mags[3] + mags[4]) / sum;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    for (int k = 0; k < KF; k++)
        for (int i = 0; i < D; i++) {
            double a = 2.0 * M_PI * (k + 1) * i / D;
            ct[k][i] = cos(a); st[k][i] = sin(a);
        }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x41465431) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != NF || H < 1 || C != 2 ||
        nw != 16 + 4L * (2L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *invsd = mu + F;
    const float *W1 = invsd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double fv[NF];
    float acc[H], s[C];
    unsigned char ob[1];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        feat(xi, fv);
        for (int h = 0; h < H; h++) {
            double a = b1[h];
            for (int j = 0; j < F; j++) a += (float)((fv[j] - mu[j]) * invsd[j]) * W1[(long)j * H + h];
            acc[h] = a > 0.0f ? (float)a : 0.0f;
        }
        for (int c = 0; c < C; c++) s[c] = b2[c];
        for (int h = 0; h < H; h++)
            for (int c = 0; c < C; c++) s[c] += acc[h] * W2[(long)h * C + c];
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        ob[0] = best;
        put_rec(stdout, ob, 1);
    }
    return 0;
}
```