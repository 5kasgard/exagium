```hypothesis
Family: label-featmlp — a small MLP over 13 deterministic hand-crafted signal features
(mean, std, half-mean gap, max deviation from mean and from median, first/second-difference
stats, lag-1 autocorrelation, sign-change count, range, linear-trend residual std and |slope|),
z-scored with training statistics and exported as float32 weights.
Why: the anomalies are generative (spike, level shift, frequency change) and each is nearly a
linear threshold in this feature space, whereas label-linear on raw quantized sinusoid bytes must
learn time-aligned templates that are brittle to phase. Features are phase-invariant and cheap
(O(64) per item, no tables), so accuracy should rise and per-item cost should fall.
Falsification: if dev accuracy of featmlp does not exceed label-linear's (or match it at lower
ns/item), the generative anomalies are not captured by these statistics and the family fails.
```
```python
"""label-featmlp: MLP over hand-crafted signal features for fixed-length anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 7, numpy only)
Weights: int32 magic 0x31525446, F, H, C; float32 mu[F], sd[F], W1[F][W], b1[W]; if H: W2[H][C], b2[C]
(W = H, or C for the linear variant). Features are computed identically in infer.c."""
import json, math, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, SAMPLES, MAX_EPOCHS, POS_W = 7, 10, 3e-3, 1e-4, 64, 600000, 100, 2.0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(V):
    n, d = V.shape
    t = np.arange(d, dtype=np.float64) - (d - 1) / 2.0
    tt = (t * t).sum()
    half = d // 2
    m = V.mean(1, keepdims=True)
    f0 = m[:, 0]
    f1 = V.std(1)
    f2 = np.abs(V[:, :half].mean(1) - V[:, half:].mean(1))
    f3 = np.abs(V - m).max(1)
    med = np.median(V, 1, keepdims=True)
    f4 = np.abs(V - med).max(1)
    d1 = V[:, 1:] - V[:, :-1]
    d2 = d1[:, 1:] - d1[:, :-1]
    f5 = np.abs(d1).mean(1)
    f6 = d1.std(1)
    f7 = np.abs(d2).mean(1)
    a = V[:, :-1] - V[:, :-1].mean(1, keepdims=True)
    b = V[:, 1:] - V[:, 1:].mean(1, keepdims=True)
    f8 = (a * b).sum(1) / np.sqrt((a * a).sum(1) * (b * b).sum(1) + 1e-12)
    f9 = (d1[:, 1:] * d1[:, :-1] < 0).sum(1).astype(np.float64)
    f10 = V.max(1) - V.min(1)
    slope = ((V - m) * t[None, :]).sum(1) / tt
    resid = V - m - slope[:, None] * t[None, :]
    f11 = resid.std(1)
    f12 = np.abs(slope)
    return np.stack([f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    V = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    F = features(V)
    mu, sd = F.mean(0), F.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = ((F - mu) / sd).astype(np.float32)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W1 = np.zeros((F, H), np.float32) if H == 0 else (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    step = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            w = np.where(yy == 1, POS_W, 1.0).astype(np.float32)
            wsum = w.sum()
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= w
            g = (P / wsum[:, None]).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            step += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                p -= LR * (m_ / (1 - 0.9 ** step)) / (np.sqrt(v_ / (1 - 0.999 ** step)) + 1e-8)
    out = struct.pack("<4i", 0x31525446, F, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-featmlp: ./infer weights.bin in.rec N
 * Reads N records of d bytes; computes 13 signal features, standardizes, MLP forward, argmax.
 * Weights: int32 magic 0x31525446, F, H, C; float32 mu[F], sd[F], W1[F][W], b1[W]; if H: W2[H][C], b2[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 1024

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31525446) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (F != 13 || C < 1 || C > 256 || H < 0 || H > 4096 ||
        nw != 16 + 4L * (2L * F + (long)F * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * W;
    const float *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[MAXD], d1[MAXD], d2[MAXD], tmp[MAXD], feat[64], hid[4096], sc[256];
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        pos += 4;
        int d = 64;
        for (int j = 0; j < d; j++) v[j] = x[pos + j] * 8.0 / 255.0 - 4.0;
        pos += k;
        double m = 0; for (int j = 0; j < d; j++) m += v[j]; m /= d;
        double var = 0; for (int j = 0; j < d; j++) { double e = v[j] - m; var += e * e; }
        double f1 = sqrt(var / d);
        int half = d / 2;
        double h1 = 0, h2 = 0;
        for (int j = 0; j < half; j++) h1 += v[j];
        for (int j = half; j < d; j++) h2 += v[j];
        h1 /= half; h2 /= d - half;
        double f3 = 0;
        for (int j = 0; j < d; j++) { double e = fabs(v[j] - m); if (e > f3) f3 = e; }
        memcpy(tmp, v, sizeof(double) * d);
        qsort(tmp, d, sizeof(double), cmpd);
        double med = 0.5 * (tmp[d / 2 - 1] + tmp[d / 2]);
        double f4 = 0;
        for (int j = 0; j < d; j++) { double e = fabs(v[j] - med); if (e > f4) f4 = e; }
        for (int j = 0; j < d - 1; j++) d1[j] = v[j + 1] - v[j];
        for (int j = 0; j < d - 2; j++) d2[j] = d1[j + 1] - d1[j];
        double f5 = 0; for (int j = 0; j < d - 1; j++) f5 += fabs(d1[j]); f5 /= d - 1;
        double v6 = 0; for (int j = 0; j < d - 1; j++) v6 += d1[j] * d1[j];
        v6 /= d - 1; double m6 = 0; for (int j = 0; j < d - 1; j++) m6 += d1[j]; m6 /= d - 1;
        double f6 = sqrt(v6 - m6 * m6);
        double f7 = 0; for (int j = 0; j < d - 2; j++) f7 += fabs(d2[j]); f7 /= d - 2;
        double ma = 0, mb = 0;
        for (int j = 0; j < d - 1; j++) { ma += v[j]; mb += v[j + 1]; }
        ma /= d - 1; mb /= d - 1;
        double cab = 0, caa = 0, cbb = 0;
        for (int j = 0; j < d - 1; j++) {
            double a = v[j] - ma, b = v[j + 1] - mb;
            cab += a * b; caa += a * a; cbb += b * b;
        }
        double f8 = cab / sqrt(caa * cbb + 1e-12);
        double f9 = 0;
        for (int j = 0; j < d - 2; j++) if (d1[j + 1] * d1[j] < 0) f9 += 1.0;
        double f10 = tmp[d - 1] - tmp[0];
        double tb = (d - 1) / 2.0, tt = 0;
        double slope = 0;
        for (int j = 0; j < d; j++) { double t = j - tb; tt += t * t; slope += (v[j] - m) * t; }
        slope /= tt;
        double rvar = 0;
        for (int j = 0; j < d; j++) { double t = j - tb; double e = v[j] - m - slope * t; rvar += e * e; }
        double f11 = sqrt(rvar / d);
        double f12 = fabs(slope);
        feat[0] = m; feat[1] = f1; feat[2] = fabs(h1 - h2); feat[3] = f3; feat[4] = f4;
        feat[5] = f5; feat[6] = f6; feat[7] = f7; feat[8] = f8; feat[9] = f9;
        feat[10] = f10; feat[11] = f11; feat[12] = f12;
        for (int f = 0; f < F; f++) feat[f] = (feat[f] - (double)mu[f]) / ((double)sd[f] > 0 ? (double)sd[f] : 1.0);
        double mx = -1e30;
        for (int w = 0; w < W; w++) {
            double a = (double)b1[w];
            for (int f = 0; f < F; f++) a += feat[f] * (double)W1[(long)f * W + w];
            hid[w] = a > 0 ? a : 0;
        }
        for (int c = 0; c < C; c++) {
            double s = (double)b2[c];
            for (int w = 0; w < W; w++) s += hid[w] * (double)W2[(long)w * C + c];
            sc[c] = s;
            if (c == 0 || s > mx) { mx = s; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```