```hypothesis
Family: feat-resmlp — a small ReLU MLP over hand-crafted anomaly features of the 64-sample window, exported as plain weights and recomputed in C (no lookup tables).
Features: (1) residuals r_i = x_i - 5-point moving average (catches ±8 sd spikes), (2) stats of r (mean|.|, std, max, min), (3) second-difference stats, (4) maximum front/back mean split (catches +6 sd level shifts), (5) Goertzel magnitudes at bins 1..10 plus a high/low spectral-energy ratio (catches frequency changes), all standardized.
Why it should do well: the three anomaly types have direct, cheap, nearly parameter-free detectors; an MLP on ~82 informative features should beat raw-pixel logistic regression (label-linear), and prior feature families (anofeat/sigfeat 0.9815) show features beat CNNs here at far lower cost.
Failure mode: if the dev accuracy does not beat label-linear (~0.96) or the features mis-detect frequency changes, the hypothesis is refuted.
Cost target: a few thousand instructions per item (one 64-point pass, 10 cheap recurrences, an 82x16x2 MLP).
```

```python
"""feat-resmlp: small ReLU MLP over hand-crafted anomaly features for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per window (all float64, matched exactly by infer.c):
  r_i = x_i - 5-point moving average of x (spikes), x_i = (byte-127.5)*8/255
  stats: mean|r|, std(r), max(r), min(r), max|d2|, mean|d2| (d2 = second difference)
  L = max over split i in 6..58 of |mean(x[:i]) - mean(x[i:])| (level shift)
  Goertzel magnitudes at bins k=1..10 via complex-rotation recurrence, and
  ratio = sum(mag 6..10) / (sum(mag 1..5) + 1e-9)   (frequency change)
Total F = 82. Standardised; hidden ReLU layer (H=16) then softmax; Adam lr 1e-2, L2 1e-4,
minibatch 64, epochs ceil(1200000/n), seed 1.
weights.bin: int32 magic 0x52464931, F, H, C; float32 mu[F], isr[F], W1[F*H], b1[H], W2[H*C], b2[C].
"""
import json, math, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, SAMPLES = 1, 16, 0.01, 1e-4, 64, 1200000
D, KMAX = 64, 10
NF = D + 6 + 1 + KMAX + 1
MAGIC = 0x52464931


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = (X.astype(np.float64) - 127.5) * (8.0 / 255.0)
    n = x.shape[0]
    sm, cnt = x.copy(), np.ones((n, D))
    for off in range(-2, 3):
        if off == 0:
            continue
        if off > 0:
            sm[:, :D - off] += x[:, off:]
            cnt[:, :D - off] += 1.0
        else:
            o = -off
            sm[:, o:] += x[:, :D - o]
            cnt[:, o:] += 1.0
    r = x - sm / cnt
    d2 = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]
    cs = np.cumsum(x, axis=1)
    total = cs[:, -1]
    L = np.zeros(n)
    for i in range(6, 59):
        m1 = cs[:, i - 1] / i
        m2 = (total - cs[:, i - 1]) / (D - i)
        L = np.maximum(L, np.abs(m1 - m2))
    mags = np.zeros((n, KMAX))
    for ki, k in enumerate(range(1, KMAX + 1)):
        th = 2.0 * math.pi * k / D
        c, s = math.cos(th), math.sin(th)
        pr = np.ones(n)
        pi = np.zeros(n)
        re = np.zeros(n)
        im = np.zeros(n)
        for i in range(D):
            re += x[:, i] * pr
            im += x[:, i] * pi
            pr, pi = pr * c - pi * s, pr * s + pi * c
        mags[:, ki] = np.sqrt(re * re + im * im) / D
    ratio = mags[:, 5:].sum(1) / (mags[:, :5].sum(1) + 1e-9)
    stats = [np.abs(r).mean(1), r.std(1), r.max(1), r.min(1),
             np.abs(d2).max(1), np.abs(d2).mean(1)]
    return np.column_stack([r] + stats + [L, mags, ratio])


def main():
    card = json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    assert X.shape[1] == D
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-8] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    n, f = Z.shape
    assert f == NF
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (f, H)) * math.sqrt(6.0 / f)).astype(np.float64)
    b1 = np.zeros(H)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float64)
    b2 = np.zeros(C)
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in (W1, b1, W2, b2)]
    params = [W1, b1, W2, b2]
    t = 0
    for _ in range(math.ceil(SAMPLES / n)):
        order = rng.permutation(n)
        for s0 in range(0, n, BATCH):
            idx = order[s0:s0 + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0.0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float64)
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
    isr = 1.0 / sd
    out = (struct.pack("<4i", MAGIC, NF, H, C)
           + mu.astype("<f4").tobytes() + isr.astype("<f4").tobytes()
           + W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
           + W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-resmlp inference: ./infer weights.bin in.rec N
 * Recomputes the same 82 features as train.py (see there), then a standardized
 * 82->H ReLU -> C MLP. Output: one byte per record, the argmax class.
 * weights.bin: int32 magic 0x52464931, F, H, C; float32 mu[F], isr[F], W1[F*H], b1[H], W2[H*C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define KMAX 10
#define NF (D + 6 + 1 + KMAX + 1)
#define MAGIC 0x52464931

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

static void features(const unsigned char *bytes, double *f) {
    double x[D], r[D], cs[D];
    for (int i = 0; i < D; i++) x[i] = ((double)bytes[i] - 127.5) * (8.0 / 255.0);
    for (int i = 0; i < D; i++) {
        double s = 0.0; int c = 0;
        for (int j = i - 2; j <= i + 2; j++)
            if (j >= 0 && j < D) { s += x[j]; c++; }
        r[i] = x[i] - s / c;
        f[i] = r[i];
    }
    double meanabs = 0.0, sumr = 0.0, maxr = r[0], minr = r[0];
    for (int i = 0; i < D; i++) { meanabs += fabs(r[i]); sumr += r[i]; if (r[i] > maxr) maxr = r[i]; if (r[i] < minr) minr = r[i]; }
    meanabs /= D;
    double mr = sumr / D, var = 0.0;
    for (int i = 0; i < D; i++) var += (r[i] - mr) * (r[i] - mr);
    var /= D;
    f[D] = meanabs;
    f[D + 1] = sqrt(var);
    f[D + 2] = maxr;
    f[D + 3] = minr;
    double maxad2 = 0.0, sumad2 = 0.0;
    for (int i = 1; i < D - 1; i++) {
        double v = fabs(x[i - 1] - 2.0 * x[i] + x[i + 1]);
        if (v > maxad2) maxad2 = v;
        sumad2 += v;
    }
    f[D + 4] = maxad2;
    f[D + 5] = sumad2 / (D - 2);
    cs[0] = x[0];
    for (int i = 1; i < D; i++) cs[i] = cs[i - 1] + x[i];
    double L = 0.0;
    for (int i = 6; i <= 58; i++) {
        double m1 = cs[i - 1] / i;
        double m2 = (cs[D - 1] - cs[i - 1]) / (D - i);
        double a = fabs(m1 - m2);
        if (a > L) L = a;
    }
    f[D + 6] = L;
    double mags[KMAX];
    for (int k = 1; k <= KMAX; k++) {
        double th = 2.0 * M_PI * k / D;
        double c = cos(th), s = sin(th);
        double pr = 1.0, pi = 0.0, re = 0.0, im = 0.0;
        for (int i = 0; i < D; i++) {
            re += x[i] * pr;
            im += x[i] * pi;
            double t = pr;
            pr = t * c - pi * s;
            pi = t * s + pi * c;
        }
        mags[k - 1] = sqrt(re * re + im * im) / D;
        f[D + 7 + (k - 1)] = mags[k - 1];
    }
    double lo = 0.0, hi = 0.0;
    for (int k = 0; k < 5; k++) lo += mags[k];
    for (int k = 5; k < KMAX; k++) hi += mags[k];
    f[NF - 1] = hi / (lo + 1e-9);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != (int32_t)MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != NF || H < 1 || C != 2 ||
        nw != 16 + 4L * (2L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4);
    const float *isr = mu + F;
    const float *W1 = isr + F;
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *xbuf = N ? slurp(argv[2], &nx) : NULL;
    double f[NF];
    double *h = malloc(sizeof(double) * H);
    double *sc = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(xbuf, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < F; j++)
                a += ((f[j] - (double)mu[j]) * (double)isr[j]) * (double)W1[(long)j * H + u];
            h[u] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < C; c++) {
            double s = b2[c];
            for (int u = 0; u < H; u++) s += h[u] * (double)W2[(long)u * C + c];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```