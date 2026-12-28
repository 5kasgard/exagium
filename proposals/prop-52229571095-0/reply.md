```hypothesis
Family: label-anofeat2 — a small handcrafted-feature MLP for anomaly windows. Instead of learning from 64 raw bytes, compute 9 interpretable per-window statistics (level, spread, max residual from a 5-sample moving average, max first difference, worst mid-window level shift, high-frequency energy ratio, max z-score, tail-mass beyond 2.5 sd, kurtosis). Anomalies here are injected spikes, level shifts, or frequency changes, and each type is directly exposed by one of these statistics, so a tiny model on them should generalize better than a linear model on raw quantized bytes while running inference in microseconds. Training is a deterministic single-thread Adam MLP (H=16) on class-weighted cross-entropy, all settings fixed (no tuning split needed). Falsification: if dev accuracy stays at or below label-linear (~0.9595) or the features miss the injected anomaly types, the family fails.
```
```python
"""label-anofeat2: handcrafted anomaly statistics + small MLP for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per 64-sample window (decoded bytes), then z-scored by train stats, then an H=16 ReLU MLP
trained with class-weighted cross-entropy (Adam). weights.bin format: int32 magic 0x41465431, D, F, H, C;
float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

D_FIXED = 64
F = 9
H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 300
MAGIC = 0x41465431


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n, D) float64 decoded-ish values (raw byte levels are fine)
    n, d = X.shape
    m = X.mean(axis=1)
    s = X.std(axis=1) + 1e-9
    z = (X - m[:, None]) / s[:, None]
    f0 = m
    f1 = X.std(axis=1)
    # moving-average residual (radius 2, clipped windows)
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(X, axis=1)], axis=1)
    idx = np.arange(d)
    lo = np.clip(idx - 2, 0, d - 1)
    hi = np.clip(idx + 2, 0, d - 1) + 1
    ma = (cs[:, hi] - cs[:, lo]) / (hi - lo)
    f2 = np.abs(X - ma).max(axis=1) / s
    diff = np.diff(X, axis=1)
    f3 = np.abs(diff).max(axis=1) / s
    f4 = np.abs(diff).std(axis=1) + 1e-9
    # worst mid-window level shift over split points 8..56
    ps = np.cumsum(X, axis=1)
    ks = np.arange(8, d - 8)
    m1 = ps[:, ks] / ks
    m2 = (ps[:, d - 1][:, None] - ps[:, ks - 1]) / (d - ks)
    f5 = np.abs(m2 - m1).max(axis=1) / s
    f6 = np.abs(z).max(axis=1)
    f7 = (np.abs(z) > 2.5).mean(axis=1)
    f8 = (z ** 4).mean(axis=1)
    return np.stack([f0, f1, f2, f3, f4, f5, f6, f7, f8], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    recs_in = records(sys.argv[2])
    recs_key = records(sys.argv[3])
    X = np.frombuffer(b"".join(recs_in), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float64)
    y = np.array([r[0] for r in recs_key], dtype=np.int64)
    C = card["classes"]
    Fx = features(X)
    mu, sd = Fx.mean(axis=0), Fx.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = ((Fx - mu) / sd).astype(np.float32)
    n = len(y)
    # class weights for imbalance
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    w = (n / (C * np.maximum(cnt, 1)))[y]
    w = (w / w.mean()).astype(np.float32)
    rng = np.random.default_rng(SEED)
    k = F
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            zb, yy, ww = Z[idx], y[idx], w[idx]
            a = zb @ W1 + b1
            h = np.maximum(a, 0)

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return P

            g = sg(h @ W2 + b2) * ww[:, None]
            g = (g / ww.sum()).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [zb.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                p -= LR * (m_ / (1 - 0.9 ** t)) / (np.sqrt(v_ / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<5i", MAGIC, X.shape[1], F, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += params[0].astype("<f4").tobytes() + params[1].astype("<f4").tobytes()
    out += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anofeat2 inference: ./infer weights.bin in.rec N
 * Recomputes the 9 handcrafted features per 64-sample window, then a small ReLU MLP.
 * weights.bin: int32 magic 0x41465431, D, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C].
 * Output: one byte per record, the argmax class. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 4096
#define MAXF 64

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 || (wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24) != 0x41465431) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t D, F, H, C;
    memcpy(&D, wb + 4, 4); memcpy(&F, wb + 8, 4); memcpy(&H, wb + 12, 4); memcpy(&C, wb + 16, 4);
    if (D < 1 || D > MAXD || F < 1 || F > MAXF || C < 1 || C > 256 || H < 1 ||
        nw != 20L + 4L * (2L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 20), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double fx[MAXF], hid[512];
    float s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double X[MAXD];
        for (int j = 0; j < D; j++) X[j] = (double)xi[j];
        double m = 0; for (int j = 0; j < D; j++) m += X[j]; m /= D;
        double v = 0; for (int j = 0; j < D; j++) v += (X[j] - m) * (X[j] - m);
        double sdv = sqrt(v / D) + 1e-9;
        double cs[MAXD + 1]; cs[0] = 0;
        for (int j = 0; j < D; j++) cs[j + 1] = cs[j] + X[j];
        double f2 = 0, f3 = 0, f5 = 0, f6 = 0, f7 = 0, f8 = 0;
        double dsum = 0, dsum2 = 0;
        for (int j = 0; j < D; j++) {
            int lo = j - 2 < 0 ? 0 : j - 2;
            int hi = j + 2 > D - 1 ? D - 1 : j + 2;
            double ma = (cs[hi + 1] - cs[lo]) / (hi - lo + 1);
            double r = fabs(X[j] - ma) / sdv; if (r > f2) f2 = r;
            double z = (X[j] - m) / sdv;
            if (fabs(z) > f6) f6 = fabs(z);
            if (fabs(z) > 2.5) f7 += 1.0;
            f8 += z * z * z * z;
            if (j + 1 < D) {
                double df = fabs(X[j + 1] - X[j]) / sdv; if (df > f3) f3 = df;
                dsum += X[j + 1] - X[j]; dsum2 += (X[j + 1] - X[j]) * (X[j + 1] - X[j]);
            }
        }
        int nd = D - 1;
        double dv = dsum2 / nd - (dsum / nd) * (dsum / nd); if (dv < 0) dv = 0;
        f8 /= D; f7 /= D;
        for (int sp = 8; sp <= D - 8; sp++) {
            double m1 = cs[sp] / sp;
            double m2 = (cs[D] - cs[sp]) / (D - sp);
            double r = fabs(m2 - m1) / sdv; if (r > f5) f5 = r;
        }
        double raw[MAXF];
        raw[0] = m; raw[1] = sdv; raw[2] = f2; raw[3] = f3;
        raw[4] = sqrt(dv) + 1e-9; raw[5] = f5; raw[6] = f6; raw[7] = f7; raw[8] = f8;
        for (int j = 0; j < F; j++) fx[j] = (raw[j] - (double)mu[j]) / ((double)sd[j] < 1e-9 ? 1e-9 : (double)sd[j]);
        for (int u = 0; u < H; u++) {
            double a = (double)b1[u];
            for (int j = 0; j < F; j++) a += fx[j] * (double)W1[(long)j * H + u];
            hid[u] = a > 0 ? a : 0;
        }
        for (int c = 0; c < C; c++) {
            double a = (double)b2[c];
            for (int u = 0; u < H; u++) a += hid[u] * (double)W2[(long)u * C + c];
            s[c] = (float)a;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```