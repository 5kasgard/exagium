```hypothesis
Family: label-anomstat — handcrafted time-series statistics + multinomial logistic head.
Anomalies here are structural (single spike, mid-window level shift, half-window frequency change), so features that
measure pointwise deviation from the local smooth sinusoid, prefix-mean drift, and a change in zero-crossing rate
between halves should separate classes almost linearly, unlike per-byte tables which must learn position-dependent
patterns from only ~360 positives. Features are baked (standardization folded into the weights) so infer.c just
computes 12 doubles per window and takes an argmax: cost per item should be far below the 64x256 table walk.
Failure mode: if the checker's anomalies are shaped differently than described (e.g. no clean sinusoid baseline), the
fixed feature set saturates near the majority floor and dev accuracy will not beat label-linear; that result refutes it.
Deterministic: fixed seed, float64 numpy, one pass of Adam, byte-identical weights on reruns.
```

```python
"""label-anomstat: handcrafted anomaly statistics + logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per 64-byte window (decoded v = b*8/255 - 4, mean mu):
 f0 max|v-mu|, f1 max|v[i]-v[i-1]|, f2 max|v[i]-v[i-2]|, f3 std of 2nd differences,
 f4 max|prefix_sum - (i+1)*mu|/n (level-shift drift), f5 |mean(half1)-mean(half2)|,
 f6..f8 zero-crossing counts (half1, half2, full), f9 max v, f10 -min v, f11 std(v).
Standardization is folded into exported weights so infer needs only raw features.
Weights: int32 magic 0x414E4F31, int32 F, int32 C; float32 W[F][C], b[C]."""
import json, struct, sys

import numpy as np

SEED, LR, EPOCHS = 1, 0.5, 400

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def feats(X):
    X = X.astype(np.float64)
    v = X * 8.0 / 255.0 - 4.0
    n = v.shape[1]
    mu = v.mean(axis=1, keepdims=True)
    f0 = np.abs(v - mu).max(axis=1)
    d1 = np.abs(np.diff(v, axis=1))
    f1 = d1.max(axis=1)
    d2 = np.abs(v[:, 2:] - v[:, :-2])
    f2 = d2.max(axis=1)
    dd = v[:, 2:] - 2 * v[:, 1:-1] + v[:, :-2]
    f3 = dd.std(axis=1)
    S = np.cumsum(v, axis=1)
    drift = np.abs(S - np.arange(1, n + 1) * mu).max(axis=1) / n
    f4 = drift
    h = n // 2
    f5 = np.abs(v[:, :h].mean(axis=1) - v[:, h:].mean(axis=1))
    def zc(block):
        z = block - block.mean(axis=1, keepdims=True)
        return (np.diff(np.sign(z)) != 0).sum(axis=1)
    f6, f7, f8 = zc(v[:, :h]), zc(v[:, h:]), zc(v)
    f9 = v.max(axis=1)
    f10 = -v.min(axis=1)
    f11 = v.std(axis=1)
    return np.stack([f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11], axis=1)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    mu_f, sd_f = F.mean(0), F.std(0); sd_f[sd_f == 0] = 1.0
    Z = (F - mu_f) / sd_f
    n = len(y)
    W = np.zeros((F.shape[1], C)); b = np.zeros(C)
    rng = np.random.default_rng(SEED)
    Y = np.zeros((n, C)); Y[np.arange(n), y] = 1.0
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, EPOCHS + 1):
        order = rng.permutation(n)
        for s in range(0, n, 128):
            idx = order[s:s + 128]
            Sc = Z[idx] @ W + b
            Sc -= Sc.max(axis=1, keepdims=True)
            P = np.exp(Sc); P /= P.sum(axis=1, keepdims=True)
            G = (P - Y[idx]) / len(idx)
            gW = Z[idx].T @ G; gb = G.sum(0)
            for p, g, m, vv in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m *= 0.9; m += 0.1 * g; vv *= 0.999; vv += 0.001 * g * g
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    # fold standardization: score = ((f - mu)/sd) @ W + b  ->  f @ (W/sd) + (b - (mu/sd)@W)
    Wo = W / sd_f[:, None]
    bo = b - (mu_f / sd_f) @ W
    out = struct.pack("<3i", 0x414E4F31, F.shape[1], C)
    out += Wo.astype("<f8").tobytes() + bo.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-anomstat: ./infer weights.bin in.rec N
 * Computes 12 handcrafted features per 64-byte window, argmax over C classes.
 * Weights: int32 magic 0x414E4F31, int32 F, int32 C; float64 W[F][C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 64
#define MAXF 32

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic; memcpy(&magic, wb, 4);
    int32_t F, C; memcpy(&F, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (magic != 0x414E4F31 || F < 1 || F > MAXF || C < 1 || C > 256 ||
        nw != 12 + 8L * ((long)F * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *W = (const double *)(wb + 12), *B = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[MAXD], f[MAXF], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k < 3 || k > MAXD) { fprintf(stderr, "item %ld bad length %u\n", i, k); return 3; }
        int n = (int)k, h = n / 2;
        double mu = 0.0;
        for (int j = 0; j < n; j++) { v[j] = xi[j] * 8.0 / 255.0 - 4.0; mu += v[j]; }
        mu /= n;
        double f0 = 0, f1 = 0, f2 = 0, s2 = 0, s2m = 0, S = 0, drift = 0;
        double m1 = 0, m2 = 0, mx = v[0], mn = v[0], var = 0;
        for (int j = 0; j < n; j++) {
            S += v[j];
            double df = fabs(S - (j + 1) * mu) / n;
            if (df > drift) drift = df;
            double da = fabs(v[j] - mu);
            if (da > f0) f0 = da;
            if (v[j] > mx) mx = v[j];
            if (v[j] < mn) mn = v[j];
            var += (v[j] - mu) * (v[j] - mu);
            if (j < h) m1 += v[j] / h; else m2 += v[j] / (n - h);
        }
        var /= n;
        for (int j = 1; j < n; j++) { double d = fabs(v[j] - v[j - 1]); if (d > f1) f1 = d; }
        for (int j = 2; j < n; j++) { double d = fabs(v[j] - v[j - 2]); if (d > f2) f2 = d; }
        for (int j = 2; j < n; j++) { double d = v[j] - 2 * v[j - 1] + v[j - 2]; s2 += d * d; s2m += d; }
        int c2 = n - 2; s2m /= c2; double f3 = sqrt(s2 / c2 - s2m * s2m);
        int zc1 = 0, zc2 = 0, zcf = 0;
        for (int j = 1; j < n; j++) {
            int a = (v[j - 1] - mu) > 0, bq = (v[j] - mu) > 0;
            if (a != bq) { zcf++; if (j - 1 < h && j < h + 1 && j < h) {} }
        }
        for (int j = 1; j < h; j++) if (((v[j - 1] - mu) > 0) != ((v[j] - mu) > 0)) zc1++;
        for (int j = h + 1; j < n; j++) if (((v[j - 1] - mu) > 0) != ((v[j] - mu) > 0)) zc2++;
        f[0] = f0; f[1] = f1; f[2] = f2; f[3] = f3; f[4] = drift;
        f[5] = fabs(m1 - m2); f[6] = zc1; f[7] = zc2; f[8] = zcf;
        f[9] = mx; f[10] = -mn; f[11] = sqrt(var);
        for (int c = 0; c < C; c++) {
            double s = B[c];
            for (int j = 0; j < F; j++) s += f[j] * W[(long)j * C + c];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```