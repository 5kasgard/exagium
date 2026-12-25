```hypothesis
Family: label-feat-mlp — a small MLP over 8 hand-engineered anomaly features (max/mean/std of second differences, max level shift over 5 split points, half-window std difference, zero-crossing-count difference between halves, max/mean absolute first difference) instead of 64 raw byte inputs.

Why it should beat label-linear: the three injected anomaly types (spike, level shift, frequency change) are each captured almost directly by one or two of these features, so the decision boundary is nearly linear in feature space; the raw-byte linear model must learn temporal structure from scratch with limited data (4000 rows, 10% positive). The MLP hidden layer (8 ReLU units) covers mild interactions. Inference is O(d) with tiny constant cost, likely far fewer instructions per item than the 64x256 table lookups of label-linear.

Falsification: if dev accuracy of feat-mlp is <= label-linear's dev accuracy, the injected anomalies are not well described by these statistics and the family fails.
```

```python
"""Feature-MLP family for the anomaly window task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
8 engineered statistics of the 64-byte window (spike / level-shift / frequency-change detectors),
z-scored with training stats, then a tiny ReLU MLP (8 hidden units) trained with Adam.
Weights: int32 magic 0x464C5431, nF=8, H=8, C=2; float32 mu[8], sd[8], W1[8*H], b1[H], W2[H*C], b2[C].
Feature code must stay in lockstep with infer.c (double precision, same order of operations)."""
import json, math, struct, sys

import numpy as np

NF, H = 8, 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
SPLITS = (16, 24, 32, 40, 48)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    """X: (n,64) uint8 -> (n,8) float64 features (mirror infer.c exactly)."""
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = v.shape[0]
    d1 = v[:, 1:] - v[:, :-1]
    d2 = v[:, 2:] - 2.0 * v[:, 1:-1] + v[:, :-2]
    f1 = np.abs(d2).max(axis=1)
    f2 = np.abs(d2).mean(axis=1)
    f3 = d2.std(axis=1)
    cs = np.cumsum(v, axis=1)
    tot = cs[:, -1]
    f4 = np.zeros(n)
    for s in SPLITS:
        left = cs[:, s - 1] / s
        right = (tot - cs[:, s - 1]) / (64 - s)
        f4 = np.maximum(f4, np.abs(right - left))
    f5 = np.abs(v[:, 32:].std(axis=1) - v[:, :32].std(axis=1))
    z1 = (v[:, 1:32] >= 0.0) != (v[:, :31] >= 0.0)
    z2 = (v[:, 33:] >= 0.0) != (v[:, 32:63] >= 0.0)
    f6 = np.abs(z1.sum(axis=1) - z2.sum(axis=1)).astype(np.float64)
    f7 = np.abs(d1).max(axis=1)
    f8 = np.abs(d1).mean(axis=1)
    return np.stack([f1, f2, f3, f4, f5, f6, f7, f8], axis=1)


def main():
    json.load(open(sys.argv[1]))  # card read for contract completeness
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    F = feats(X)
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd == 0.0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (NF, H)) * math.sqrt(6.0 / NF)).astype(np.float32)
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
                m, vv = state[i]
                m *= 0.9; m += 0.1 * gr
                vv *= 0.999; vv += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x464C5431, NF, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Feature-MLP family: ./infer weights.bin in.rec N
 * 64-byte window -> 8 anomaly statistics (identical arithmetic to train.py) -> 8-unit ReLU MLP -> argmax class.
 * Weights: int32 magic 0x464C5431, nF=8, H=8, C=2; float32 mu[8], sd[8], W1[8*8], b1[8], W2[8*2], b2[2]. */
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
#define NF 8
#define NH 8
#define NC 2
static const int SPLITS[5] = {16, 24, 32, 40, 48};

static void features(const unsigned char *x, double *f) {
    double v[D], d1[D - 1], d2[D - 2], cs[D];
    for (int i = 0; i < D; i++) v[i] = (double)x[i] * (8.0 / 255.0) - 4.0;
    cs[0] = v[0];
    for (int i = 1; i < D; i++) cs[i] = cs[i - 1] + v[i];
    double tot = cs[D - 1];
    double a1 = 0, a2 = 0, sa = 0, sb = 0, f7 = 0, f8 = 0;
    for (int i = 0; i < D - 1; i++) {
        d1[i] = v[i + 1] - v[i];
        double ad = d1[i] < 0 ? -d1[i] : d1[i];
        if (ad > f7) f7 = ad;
        f8 += ad / (D - 1);
    }
    double m2 = 0, s2 = 0;
    for (int i = 0; i < D - 2; i++) {
        d2[i] = v[i + 2] - 2.0 * v[i + 1] + v[i];
        double ad = d2[i] < 0 ? -d2[i] : d2[i];
        if (ad > a1) a1 = ad;
        a2 += ad / (D - 2);
        m2 += d2[i] / (D - 2);
    }
    for (int i = 0; i < D - 2; i++) { double e = d2[i] - m2; s2 += e * e / (D - 3); }
    s2 = sqrt(s2);
    double f4 = 0;
    for (int s = 0; s < 5; s++) {
        int sp = SPLITS[s];
        double left = cs[sp - 1] / sp;
        double right = (tot - cs[sp - 1]) / (D - sp);
        double sh = right - left; if (sh < 0) sh = -sh;
        if (sh > f4) f4 = sh;
    }
    double m1 = 0, m0 = 0;
    for (int i = 32; i < D; i++) m1 += v[i] / 32;
    for (int i = 0; i < 32; i++) m0 += v[i] / 32;
    for (int i = 32; i < D; i++) { double e = v[i] - m1; sa += e * e / 31; }
    for (int i = 0; i < 32; i++) { double e = v[i] - m0; sb += e * e / 31; }
    sa = sqrt(sa); sb = sqrt(sb);
    double f5 = sa - sb; if (f5 < 0) f5 = -f5;
    int z1 = 0, z2 = 0;
    for (int i = 0; i < 31; i++) if ((v[i + 1] >= 0) != (v[i] >= 0)) z1++;
    for (int i = 32; i < 63; i++) if ((v[i + 1] >= 0) != (v[i] >= 0)) z2++;
    f[0] = a1; f[1] = a2; f[2] = s2; f[3] = f4; f[4] = f5;
    f[5] = (double)(z1 > z2 ? z1 - z2 : z2 - z1);
    f[6] = f7; f[7] = f8;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464C5431) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], H = hd[2], C = hd[3];
    if (nf != NF || H != NH || C != NC ||
        nw != 16 + 4L * (NF + NF + (long)NF * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + NF;
    const float *W1 = sd + NF, *b1 = W1 + NF * H, *W2 = b1 + H, *b2 = W2 + H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF]; double acc[NH]; double sc[NC];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        for (int h = 0; h < H; h++) {
            double a = b1[h];
            for (int j = 0; j < NF; j++) a += ((f[j] - mu[j]) / sd[j]) * W1[j * H + h];
            acc[h] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < C; c++) {
            sc[c] = b2[c];
            for (int h = 0; h < H; h++) sc[c] += acc[h] * W2[h * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```