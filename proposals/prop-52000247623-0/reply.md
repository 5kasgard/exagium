```hypothesis
Family: label-wavefeat — hand-crafted sinusoid-residual features + tiny ReLU head.
Idea: anomaly windows are 64-sample noisy sinusoids; spikes and level shifts show up as large
second-difference / split-mean residuals, and frequency changes shift the local curvature coefficient
omega^2 = -(x.d2)/(x.x) between halves. Ten cheap per-window features (max/mean |d2|, omega^2,
max/mean |resid|, tail fraction, max split-mean gap, half-to-half omega^2 and RMS ratios, max 5-tap
residual average) summarize the whole window, so a 10->8->2 MLP should separate classes far better
than the per-byte linear table, while inference stays a few hundred arithmetic ops plus a tiny
forward pass (well under the ~2400 of label-linear, and far under feat-mlp's 494k).
Falsified if dev accuracy does not clearly beat label-linear's 0.9595, or if the C feature code
mismatches numpy features (train/infer byte-mismatch would show as poor dev score).
```

```python
"""label-wavefeat: sinusoid-residual window features + small ReLU head.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (computed identically in infer.c, double precision):
 0 max|d2|, 1 mean|d2|, 2 omega^2 (clipped [0,4]), 3 max|resid|, 4 mean|resid|,
 5 frac(|resid|>3 sd), 6 max split-mean gap, 7 half omega^2 difference, 8 half RMS ratio,
 9 max |5-tap moving average of resid|.
Weights: int32 magic 0x57464531, F, H, C; float32 mu[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 8
NF = 10
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 400000, 200


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def whalf(seg):
    dd2 = np.zeros_like(seg)
    dd2[:, 1:-1] = seg[:, 2:] - 2 * seg[:, 1:-1] + seg[:, :-2]
    return -(seg * dd2).sum(1) / ((seg * seg).sum(1) + 1e-9)


def features(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = x.shape
    d2 = np.zeros_like(x)
    d2[:, 1:-1] = x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]
    w2 = np.clip(-(x * d2).sum(1) / ((x * x).sum(1) + 1e-9), 0.0, 4.0)
    resid = d2 + w2[:, None] * x
    s = resid.std(1) + 1e-9
    F = np.zeros((n, NF))
    F[:, 0] = np.abs(d2).max(1)
    F[:, 1] = np.abs(d2).mean(1)
    F[:, 2] = w2
    F[:, 3] = np.abs(resid).max(1)
    F[:, 4] = np.abs(resid).mean(1)
    F[:, 5] = (np.abs(resid) > 3 * s[:, None]).mean(1)
    cs = np.cumsum(x, axis=1)
    tot = cs[:, -1]
    best = np.zeros(n)
    for t in range(8, 57):
        best = np.maximum(best, np.abs(cs[:, t - 1] / t - (tot - cs[:, t - 1]) / (d - t)))
    F[:, 6] = best
    h = d // 2
    F[:, 7] = whalf(x[:, :h]) - whalf(x[:, h:])
    F[:, 8] = np.sqrt((x[:, :h] ** 2).mean(1) + 1e-9) / np.sqrt((x[:, h:] ** 2).mean(1) + 1e-9)
    cs2 = np.concatenate([np.zeros((n, 1)), np.cumsum(resid, axis=1)], axis=1)
    F[:, 9] = np.abs((cs2[:, 5:] - cs2[:, :-5]) / 5.0).max(1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Z = features(X)
    mu, sd = Z.mean(0), Z.std(0)
    sd[sd < 1e-9] = 1.0
    Z = ((Z - mu) / sd).astype(np.float32)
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
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            hact = np.maximum(a, 0)
            S = hact @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), hact.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x57464531, NF, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += params[0].astype("<f4").tobytes() + params[1].astype("<f4").tobytes()
    out += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-wavefeat: ./infer weights.bin in.rec N
 * Reads weights from train.py (magic 0x57464531), recomputes the 10 window features in double,
 * standardizes, applies ReLU MLP, writes one byte (argmax class, first max wins) per record. */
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
#define NF 10
#define MAXD 4096

static double x[MAXD], d2[MAXD], resid[MAXD], cs[MAXD + 1], rcs[MAXD + 1];
static double F[NF];

static void compute_features(const unsigned char *b, int d) {
    for (int i = 0; i < d; i++) x[i] = (double)b[i] * (8.0 / 255.0) - 4.0;
    for (int i = 0; i < d; i++) d2[i] = 0.0;
    for (int i = 1; i < d - 1; i++) d2[i] = x[i + 1] - 2.0 * x[i] + x[i - 1];
    double num = 0.0, den = 0.0;
    for (int i = 0; i < d; i++) { num += x[i] * d2[i]; den += x[i] * x[i]; }
    double w2 = -num / (den + 1e-9);
    if (w2 < 0.0) w2 = 0.0;
    if (w2 > 4.0) w2 = 4.0;
    double ar = 0.0, am = 0.0, arm = 0.0, amm = 0.0, rs = 0.0, rsm = 0.0;
    cs[0] = 0.0; rcs[0] = 0.0;
    for (int i = 0; i < d; i++) {
        resid[i] = d2[i] + w2 * x[i];
        double ad = fabs(d2[i]), ar2 = fabs(resid[i]);
        if (ad > ar) ar = ad;
        am += ad / d;
        if (ar2 > arm) arm = ar2;
        rsm += ar2 / d;
        rs += resid[i] * resid[i];
        cs[i + 1] = cs[i] + x[i];
        rcs[i + 1] = rcs[i] + resid[i];
    }
    double sd = sqrt(rs / d - rsm * rsm) + 1e-9;
    double frac = 0.0;
    for (int i = 0; i < d; i++) if (fabs(resid[i]) > 3.0 * sd) frac += 1.0 / d;
    double best = 0.0, tot = cs[d];
    for (int t = 8; t <= 56 && t < d; t++) {
        double gap = fabs(cs[t] / t - (tot - cs[t]) / (d - t));
        if (gap > best) best = gap;
    }
    int h = d / 2;
    double whalf(int a, int b) {
        double n2 = 0.0, dd = 0.0, loc[MAXD];
        for (int i = a; i < b; i++) {
            int j = i - a, m = b - a;
            loc[j] = (j > 0 && j < m - 1) ? x[i + 1] - 2.0 * x[i] + x[i - 1] : 0.0;
            n2 += x[i] * loc[j]; dd += x[i] * x[i];
        }
        (void)m;
        return -n2 / (dd + 1e-9);
    }
    F[0] = ar; F[1] = am; F[2] = w2; F[3] = arm; F[4] = rsm; F[5] = frac; F[6] = best;
    F[7] = whalf(0, h) - whalf(h, d);
    double ra = 0.0, rb = 0.0;
    for (int i = 0; i < h; i++) { ra += x[i] * x[i]; rb += x[h + i] * x[h + i]; }
    F[8] = sqrt(ra / h + 1e-9) / sqrt(rb / (d - h) + 1e-9);
    double mbest = 0.0;
    for (int i = 0; i + 5 <= d; i++) {
        double m = (rcs[i + 5] - rcs[i]) / 5.0;
        if (fabs(m) > mbest) mbest = fabs(m);
    }
    F[9] = mbest;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "\x31\x45\x46\x57", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t FI, HI, CI;
    memcpy(&FI, wb + 4, 4); memcpy(&HI, wb + 8, 4); memcpy(&CI, wb + 12, 4);
    int Fc = FI, Hc = HI, Cc = CI;
    if (Fc != NF || Hc < 1 || Hc > 4096 || Cc < 1 || Cc > 256 ||
        nw != 16 + 4L * (2 * Fc + (long)Fc * Hc + Hc + (long)Hc * Cc + Cc)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sd = mu + Fc;
    const float *W1 = sd + Fc, *b1 = W1 + (long)Fc * Hc;
    const float *W2 = b1 + Hc, *b2 = W2 + (long)Hc * Cc;
    unsigned char *xbuf = N ? slurp(argv[2], &nx) : NULL;
    double *acc = malloc(sizeof(double) * Hc);
    float *s = malloc(sizeof(float) * Cc);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *r = next_rec(xbuf, nx, &pos, &k);
        if ((int)k != 64 || k > MAXD) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(r, (int)k);
        for (int u = 0; u < Hc; u++) {
            double a = b1[u];
            for (int f = 0; f < NF; f++) a += ((F[f] - (double)mu[f]) / (double)sd[f]) * (double)W1[(long)f * Hc + u];
            acc[u] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < Cc; c++) {
            float v = b2[c];
            for (int u = 0; u < Hc; u++) v += (float)acc[u] * W2[(long)u * Cc + c];
            s[c] = v;
        }
        unsigned char best = 0;
        for (int c = 1; c < Cc; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```