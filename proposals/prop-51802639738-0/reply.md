```hypothesis
Family: label-featmlp — a feature-engineered MLP for anomaly windows. Instead of learning from raw bytes, train.py extracts 14 deterministic anomaly-shaped features per 64-sample window (spike: max |1st/2nd difference|, tail counts; level shift: max |residual from a least-squares line|; frequency change: block energy ratio, sign-change count; plus gross stats), then trains a small standardized ReLU MLP (Adam, fixed seed) and exports the feature means/sds and both weight matrices. The three injected anomaly types each map onto explicit features, so a linear model on raw quantized bytes (label-linear) needs many table rows to approximate them while this model gets them directly; cost per item is ~14 feature passes + a tiny dot-product stack, far below 64xW table lookups. Failure mode: if the dev accuracy does not exceed label-linear (or cost does not drop below it at equal accuracy), the hand features are redundant with what the table model already learns, and the family should be dropped.
```

```python
"""label-featmlp: engineered anomaly features + small standardized ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features (computed identically in train.py and infer.c, double precision):
 0 mean(v) 1 std(v) 2 max|v-mean| 3 max|d1| 4 std(d1) 5 max|d2| 6 max-min 7 range(d1)
 8 block energy ratio (4 blocks of 16) 9 max|lin residual| 10 std(lin residual)
 11 sign changes of d1 12 count |d1|>3*std(d1) 13 mean|d2|;  v = b*(8/255)-4.
Weights: int32 magic 0x41454D46, NF, H, C; float32 mu[NF], sd[NF], W1[NF*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 12
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 200
NF, MAGIC = 14, 0x41454D46
SC = 8.0 / 255.0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(B):
    v = B * SC - 4.0
    d1 = np.diff(v, axis=1)
    d2 = np.diff(d1, axis=1)
    m = v.mean(axis=1, keepdims=True)
    s1 = d1.mean(axis=1, keepdims=True)
    F = np.empty((B.shape[0], NF))
    F[:, 0] = m[:, 0]
    F[:, 1] = np.sqrt(((v - m) ** 2).mean(axis=1))
    F[:, 2] = np.abs(v - m).max(axis=1)
    F[:, 3] = np.abs(d1).max(axis=1)
    F[:, 4] = np.sqrt(((d1 - s1) ** 2).mean(axis=1))
    F[:, 5] = np.abs(d2).max(axis=1)
    F[:, 6] = v.max(axis=1) - v.min(axis=1)
    F[:, 7] = d1.max(axis=1) - d1.min(axis=1)
    e = np.stack([ (d1[:, a:b] ** 2).mean(axis=1) for a, b in ((0,15),(15,31),(31,47),(47,62)) ], axis=1)
    F[:, 8] = e.max(axis=1) / (e.mean(axis=1) + 1e-9)
    t = np.arange(64) - 31.5
    beta = (t[None, :] * v).sum(axis=1) / (t * t).sum()
    r = v - beta[:, None] * t[None, :]
    rm = r.mean(axis=1, keepdims=True)
    F[:, 9] = np.abs(r).max(axis=1)
    F[:, 10] = np.sqrt(((r - rm) ** 2).mean(axis=1))
    F[:, 11] = (d1[:, :-1] * d1[:, 1:] < 0).sum(axis=1).astype(np.float64)
    F[:, 12] = (np.abs(d1) > 3.0 * (np.sqrt(((d1 - s1) ** 2).mean(axis=1))[:, None] + 1e-9)).sum(axis=1).astype(np.float64)
    F[:, 13] = np.abs(d2).mean(axis=1)
    return F


def main():
    json.load(open(sys.argv[1]))
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    F = features(Xb)
    mu, sd = F.mean(0), F.std(0) + 1e-9
    Z = ((F - mu) / sd).astype(np.float64)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float64)
    b1 = np.zeros(H); W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float64); b2 = np.zeros(C)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1; h = np.maximum(a, 0)
            S = h @ W2 + b2; S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float64)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                mm, vv = state[i]
                mm *= 0.9; mm += 0.1 * gr; vv *= 0.999; vv += 0.001 * gr * gr
                p -= LR * (mm / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, NF, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featmlp: ./infer weights.bin in.rec N  — engineered features + ReLU MLP.
 * Weights: int32 magic 0x41454D46, NF, H, C; f32 mu[NF], sd[NF], W1[NF*H], b1[H], W2[H*C], b2[C].
 * Features must match train.py's features() exactly (see there). Output: one byte class per record. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 14
#define SC (8.0 / 255.0)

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

static double v64[64], d1[63], d2[62];

static void feats(const unsigned char *b, double *F) {
    double m = 0, s1 = 0;
    for (int i = 0; i < 64; i++) { v64[i] = b[i] * SC - 4.0; m += v64[i]; }
    m /= 64.0;
    for (int i = 0; i < 63; i++) { d1[i] = v64[i + 1] - v64[i]; s1 += d1[i]; }
    s1 /= 63.0;
    for (int i = 0; i < 62; i++) d2[i] = d1[i + 1] - d1[i];
    double ss = 0, a3 = 0, s4 = 0, a5 = 0, s6 = 0, a7 = 0, s8 = 0, a8 = 0, lo = 1e30, hi = -1e30;
    double dlo = 1e30, dhi = -1e30, sad2 = 0, sgc = 0, ntail = 0;
    for (int i = 0; i < 64; i++) {
        double dv = v64[i] - m; ss += dv * dv;
        double av = dv < 0 ? -dv : dv; if (av > a3) a3 = av;
        if (v64[i] < lo) lo = v64[i];
        if (v64[i] > hi) hi = v64[i];
    }
    for (int i = 0; i < 63; i++) {
        double dv = d1[i] - s1; s4 += dv * dv;
        double ad = d1[i] < 0 ? -d1[i] : d1[i]; if (ad > a5) a5 = ad;
        if (d1[i] < dlo) dlo = d1[i];
        if (d1[i] > dhi) dhi = d1[i];
        if (i < 62) { sad2 += (d2[i] < 0 ? -d2[i] : d2[i]); double a2 = d2[i] < 0 ? -d2[i] : d2[i]; if (a2 > a8) a8 = a2; }
        if (i < 62 && d1[i] * d1[i + 1] < 0) sgc += 1.0;
    }
    for (int blk = 0; blk < 4; blk++) {
        int a = blk == 0 ? 0 : blk == 1 ? 15 : blk == 2 ? 31 : 47;
        int e = blk == 0 ? 15 : blk == 1 ? 31 : blk == 2 ? 47 : 62;
        double se = 0;
        for (int i = a; i < e; i++) se += d1[i] * d1[i];
        double en = se / (e - a);
        if (en > s6) s6 = en;
        s8 += en;
    }
    F[8] = s6 / (s8 / 4.0 + 1e-9);
    /* least-squares line, t centered */
    double beta = 0, denom = 0, rmax = 0, rm = 0, rs = 0;
    for (int i = 0; i < 64; i++) { double t = i - 31.5; beta += t * v64[i]; denom += t * t; }
    beta /= denom;
    for (int i = 0; i < 64; i++) { double t = i - 31.5; v64[i] -= beta * t; rm += v64[i]; }
    rm /= 64.0;
    for (int i = 0; i < 64; i++) {
        double r = v64[i], ar = r < 0 ? -r : r;
        if (ar > rmax) rmax = ar;
        double dr = r - rm; rs += dr * dr;
    }
    double sd1 = s4 / 63.0, s4r = sd1 < 0 ? -sd1 : sd1; s4r = s4r; /* sqrt below */
    double stdd1 = s4r;
    /* recompute cleanly to match numpy order */
    stdd1 = s4 / 63.0; stdd1 = stdd1; /* placeholder replaced below */
    {
        double q = s4 / 63.0;
        /* sqrt via loop-free Newton on double is overkill; use library */
        stdd1 = sqrt(q);
    }
    for (int i = 0; i < 63; i++) {
        double ad = d1[i] < 0 ? -d1[i] : d1[i];
        if (ad > 3.0 * (stdd1 + 1e-9)) ntail += 1.0;
    }
    F[0] = m;
    F[1] = sqrt(ss / 64.0);
    F[2] = a3;
    F[3] = a5;
    F[4] = stdd1;
    F[5] = a8;
    F[6] = hi - lo;
    F[7] = dhi - dlo;
    F[9] = rmax;
    F[10] = sqrt(rs / 64.0);
    F[11] = sgc;
    F[12] = ntail;
    F[13] = sad2 / 62.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || (wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24) != 0x41454D46) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t H = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    int32_t C = wb[12] | wb[13] << 8 | wb[14] << 16 | (int32_t)wb[15] << 24;
    if (nf != NF || H < 1 || H > 4096 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * nf + (long)nf * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sd = mu + nf;
    const float *W1 = sd + nf, *b1 = W1 + (long)nf * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[NF], acc[H], s[C];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        feats(xi, F);
        for (int h = 0; h < H; h++) {
            double a = b1[h];
            for (int j = 0; j < NF; j++) a += ((F[j] - (double)mu[j]) / (double)sd[j]) * (double)W1[(long)j * H + h];
            acc[h] = a > 0.0 ? a : 0.0;
        }
        for (int c = 0; c < C; c++) {
            double t = b2[c];
            for (int h = 0; h < H; h++) t += acc[h] * (double)W2[(long)h * C + c];
            s[c] = t;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```