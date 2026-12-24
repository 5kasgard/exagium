```hypothesis
Family: "feat-mlp" — a feature-engineered detector plus small ReLU MLP, unlike any existing family.
Anomaly types here are structured: a ±8 sd spike, a +6 sd level shift, or a local frequency change on a
noisy sinusoid. Instead of letting a generic table model rediscover them from raw bytes, I compute 15
explicit features per window (linear-detrend residual stats, max first/second differences of residual and
raw signal, best split-point level-shift contrast, and per-half-window Goertzel amplitudes at 8 bins giving
a spectral-change ratio, peak amplitude, and concentration), standardize them, and train an H=16 hidden MLP
in numpy (Adam, fixed seed, deterministic). The C infer recomputes the same features and runs the forward
pass; cost per item is ~a few thousand flops, far below the table model's 64*256*W lookups, and accuracy
should beat label-linear because the discriminative statistics are directly exposed. If dev accuracy does
not exceed the majority floor by a clear margin or match label-linear, the feature set is wrong and the
family fails.
```

```python
"""feat-mlp: engineered anomaly features + small ReLU MLP for the anomaly label task.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
15 features per 64-sample window (dequantized x = b*8/255 - 4): linear-detrend residual stats, diff stats,
best split level-shift contrast, half-window Goertzel spectral features, median deviation.
Weights: int32 magic 0x414E4631, nf, H, C; float32 mean[nf], sd[nf], W1[nf*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 400000, 200
MAGIC = 0x414E4631


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(Xb):
    x = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    t = np.arange(64, dtype=np.float64)
    tc = t - t.mean()
    xm = x.mean(1, keepdims=True)
    slope = ((x - xm) * tc).sum(1, keepdims=True) / (tc * tc).sum()
    r = x - xm - slope * tc
    d1x = np.diff(x, axis=1)
    d1r = np.diff(r, axis=1)
    d2r = r[:, 2:] - 2 * r[:, 1:-1] + r[:, :-2]
    d2x = x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]
    ar = np.abs(r)
    srt = np.sort(ar, 1)
    F = [ar.mean(1), r.std(1), ar.max(1), srt[:, -2],
         np.abs(d1r).max(1), np.abs(d1r).mean(1), np.abs(d2r).max(1),
         np.abs(d1x).max(1), np.abs(d1x).mean(1), np.abs(d2x).max(1)]
    sh = [np.abs(r[:, :s].mean(1) - r[:, s:].mean(1)) for s in (16, 32, 48)]
    F.append(np.max(sh, 0))
    ang = 2 * np.pi * np.outer(np.arange(64), np.arange(1, 9)) / 64.0
    cs, sn = np.cos(ang), np.sin(ang)

    def amp(seg, off, L):
        re = seg @ cs[off:off + L]
        im = seg @ sn[off:off + L]
        return 2 * np.hypot(re, im) / L

    a1 = amp(x[:, :32], 0, 32)
    a2 = amp(x[:, 32:], 32, 32)
    af = amp(x, 0, 64)
    F.append(np.max(np.abs(a1 - a2) / (a1 + a2 + 1e-9), 1))
    F.append(af.max(1))
    F.append(af.max(1) / (af.sum(1) + 1e-9))
    med = np.median(x, 1, keepdims=True)
    F.append(np.abs(x - med).max(1))
    return np.stack(F, 1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    n, nf = F.shape
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (nf, H)) * math.sqrt(6.0 / nf)).astype(np.float32)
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
    out = struct.pack("<4i", MAGIC, nf, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-mlp infer: ./infer weights.bin in.rec N
 * Recomputes the 15 engineered features (see train.py) per 64-byte record and runs a small ReLU MLP.
 * Format: int32 magic 0x414E4631, nf, H, C; float32 mean[nf], sd[nf], W1[nf*H], b1[H], W2[H*C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x414E4631
#define D 64
#define KB 8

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
    return (x > y) - (x < y);
}

static double ctab[KB][D], stab[KB][D];

static void init_tabs(void) {
    for (int k = 0; k < KB; k++)
        for (int i = 0; i < D; i++) {
            double a = 2.0 * M_PI * (k + 1) * i / D;
            ctab[k][i] = cos(a); stab[k][i] = sin(a);
        }
}

static void amps(const double *x, int off, int L, double *a) {
    for (int k = 0; k < KB; k++) {
        double re = 0, im = 0;
        for (int i = 0; i < L; i++) {
            re += x[off + i] * ctab[k][off + i];
            im += x[off + i] * stab[k][off + i];
        }
        a[k] = 2.0 * hypot(re, im) / L;
    }
}

static void features(const unsigned char *b, const float *mean, const float *sd, double *z) {
    double x[D], r[D], tc[D], F[16];
    double tsum = 0, tc2 = 0, xm = 0;
    for (int i = 0; i < D; i++) { x[i] = b[i] * (8.0 / 255.0) - 4.0; xm += x[i]; tc[i] = i - 31.5; tc2 += tc[i] * tc[i]; }
    xm /= D;
    double num = 0;
    for (int i = 0; i < D; i++) num += (x[i] - xm) * tc[i];
    double slope = num / tc2;
    double m1 = -1e30, m2 = -1e30, sar = 0, sr2 = 0;
    for (int i = 0; i < D; i++) {
        r[i] = x[i] - xm - slope * tc[i];
        double ar = fabs(r[i]); sar += ar; sr2 += r[i] * r[i];
        if (ar > m1) { m2 = m1; m1 = ar; } else if (ar > m2) m2 = ar;
    }
    sar /= D; double rsd = sqrt(sr2 / D - sar * sar);
    double md1r = 0, ad1r = 0, md2r = 0;
    for (int i = 0; i < D - 1; i++) { double v = fabs(r[i + 1] - r[i]); ad1r += v; if (v > md1r) md1r = v; }
    ad1r /= D - 1;
    for (int i = 0; i < D - 2; i++) {
        double v = fabs(r[i + 2] - 2 * r[i + 1] + r[i]);
        if (v > md2r) md2r = v;
    }
    double md1x = 0, ad1x = 0, md2x = 0;
    for (int i = 0; i < D - 1; i++) { double v = fabs(x[i + 1] - x[i]); ad1x += v; if (v > md1x) md1x = v; }
    ad1x /= D - 1;
    for (int i = 0; i < D - 2; i++) {
        double v = fabs(x[i + 2] - 2 * x[i + 1] + x[i]);
        if (v > md2x) md2x = v;
    }
    double shift = 0;
    int sp[3] = {16, 32, 48};
    for (int s = 0; s < 3; s++) {
        int k = sp[s]; double l = 0, rr = 0;
        for (int i = 0; i < k; i++) l += r[i];
        for (int i = k; i < D; i++) rr += r[i];
        double v = fabs(l / k - rr / (D - k));
        if (v > shift) shift = v;
    }
    double a1[KB], a2[KB], af[KB], sdiff = 0, amax = 0, asum = 0;
    amps(x, 0, 32, a1); amps(x, 32, 32, a2); amps(x, 0, D, af);
    for (int k = 0; k < KB; k++) {
        double v = fabs(a1[k] - a2[k]) / (a1[k] + a2[k] + 1e-9);
        if (v > sdiff) sdiff = v;
        if (af[k] > amax) amax = af[k];
        asum += af[k];
    }
    double med;
    { double s[D]; memcpy(s, x, sizeof s); qsort(s, D, sizeof(double), cmpd); med = (s[31] + s[32]) / 2.0; }
    double mmed = 0;
    for (int i = 0; i < D; i++) { double v = fabs(x[i] - med); if (v > mmed) mmed = v; }
    F[0] = sar; F[1] = rsd; F[2] = m1; F[3] = m2; F[4] = md1r; F[5] = ad1r; F[6] = md2r;
    F[7] = md1x; F[8] = ad1x; F[9] = md2x; F[10] = shift;
    F[11] = sdiff; F[12] = amax; F[13] = amax / (asum + 1e-9); F[14] = mmed;
    int nf = 15;
    for (int i = 0; i < nf; i++) z[i] = (F[i] - mean[i]) / sd[i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf, H, C;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4); memcpy(&H, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != MAGIC || nf < 1 || nf > 64 || H < 1 || H > 256 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * nf + (long)nf * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    const float *mean = (const float *)(wb + 16), *sd = mean + nf;
    const float *W1 = sd + nf, *b1 = W1 + (long)nf * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    init_tabs();
    double z[64], hid[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, mean, sd, z);
        for (int h = 0; h < H; h++) {
            double a = b1[h];
            const float *w = W1 + (long)h * nf;
            for (int j = 0; j < nf; j++) a += z[j] * w[j];
            hid[h] = a > 0.0 ? a : 0.0;
        }
        int best = 0; double bs = -1e300;
        for (int c = 0; c < C; c++) {
            double s = b2[c];
            for (int h = 0; h < H; h++) s += hid[h] * W2[(long)h * C + c];
            if (s > bs) { bs = s; best = c; }
        }
        unsigned char o = (unsigned char)best;
        put_rec(stdout, &o, 1);
    }
    return 0;
}
```