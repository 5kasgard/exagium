```hypothesis
Family: label-featlog ("residual-feature logistic"). Instead of learning per-byte tables, train.py extracts
deterministic signal features per 64-sample window (decoded from bytes): max |first diff|, max |second diff|
(spike detector), first-half vs second-half mean (level-shift detector), diff std, mean/max residual after a
3-tap moving average and lag-1 autocorr of the diff (frequency-change detector), plus range. A logistic model
is fit on standardized features. These features align directly with the three injected anomaly types, so a
linear separator on them should beat a per-byte linear table that must waste capacity on phase-aligned sinusoid
structure; inference is ~15 float ops per sample, cheaper than the 64x2 table lookups. Failure mode: if spikes/
shifts are heavily smeared by quantization+noise so features overlap between classes, dev accuracy will be at or
below label-linear; that outcome would refute the hypothesis.
```
```python
"""label-featlog: logistic regression on handcrafted anomaly features for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features (on values v = byte/255*8-4): max|d1|, max|d2|, mean1-2 (halves), std(d1), mean|r| and max|r|
after 3-tap moving average, lag-1 autocorr of d1, range(v).
Weights: int32 magic 0x52455331, F, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x52455331
SEED = 1
ITERS, LR, L2 = 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    V = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    d1 = np.diff(V, axis=1)
    d2 = np.diff(V, 2, axis=1)
    f_maxd1 = np.abs(d1).max(axis=1)
    f_maxd2 = np.abs(d2).max(axis=1)
    f_shift = V[:, :32].mean(axis=1) - V[:, 32:].mean(axis=1)
    f_sd1 = d1.std(axis=1)
    c = np.cumsum(np.pad(V, ((0, 0), (1, 1))), axis=1)
    ma = (c[:, 3:] - c[:, :-3]) / 3.0  # moving average, window 3, valid
    r = (V[:, 1:-1] - ma)
    f_mres = np.abs(r).mean(axis=1)
    f_xres = np.abs(r).max(axis=1)
    m = d1.mean(axis=1, keepdims=True)
    s = d1.std(axis=1)
    f_ac = ((d1[:, :-1] - m) * (d1[:, 1:] - m)).mean(axis=1) / (s * s + 1e-12)
    f_rng = V.max(axis=1) - V.min(axis=1)
    return np.stack([f_maxd1, f_maxd2, f_shift, f_sd1, f_mres, f_xres, f_ac, f_rng], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    n = Z.shape[0]
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((F.shape[1], C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, ITERS + 1):
        S = Z @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(axis=0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, F.shape[1], C)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W.astype("<f8").tobytes() + b.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-featlog: ./infer weights.bin in.rec N
 * Weight format: int32 magic 0x52455331, F, C; float64 mu[F], sd[F], W[F][C], b[C].
 * Features computed identically to train.py on v = byte/255*8-4. Output: one byte class per record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 4096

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

#define NF 8

static void compute_feats(const unsigned char *x, int d, double *f) {
    double v[MAXD];
    if (d < 4 || d > MAXD) d = d < 4 ? 4 : MAXD; /* guarded below by caller check */
    for (int i = 0; i < d; i++) v[i] = (double)x[i] / 255.0 * 8.0 - 4.0;
    double maxd1 = -1e30, maxd2 = -1e30, s1 = 0, s2 = 0, sd1 = 0;
    for (int i = 0; i < d; i++) { if (i < d / 2) s1 += v[i]; else s2 += v[i]; }
    s1 /= (d / 2); s2 /= (d - d / 2);
    double m1 = 0;
    for (int i = 0; i + 1 < d; i++) { double a = v[i + 1] - v[i]; m1 += a; if (fabs(a) > maxd1) maxd1 = fabs(a); }
    m1 /= (d - 1);
    for (int i = 0; i + 1 < d; i++) { double a = v[i + 1] - v[i] - m1; sd1 += a * a; }
    sd1 = sqrt(sd1 / (d - 1));
    for (int i = 0; i + 2 < d; i++) { double a = v[i + 2] - 2 * v[i + 1] + v[i]; if (fabs(a) > maxd2) maxd2 = fabs(a); }
    double mres = 0, xres = 0, mn = 1e30, mx = -1e30;
    for (int i = 0; i < d; i++) { if (v[i] < mn) mn = v[i]; if (v[i] > mx) mx = v[i]; }
    for (int i = 1; i + 1 < d; i++) {
        double r = v[i] - (v[i - 1] + v[i] + v[i + 1]) / 3.0;
        mres += fabs(r) / (d - 2);
        if (fabs(r) > xres) xres = fabs(r);
    }
    /* lag-1 autocorr of d1 */
    double num = 0;
    for (int i = 0; i + 1 < d - 1; i++) {
        double a = v[i + 1] - v[i] - m1, b = v[i + 2] - v[i + 1] - m1;
        num += a * b;
    }
    double ac = num / ((d - 2) * (sd1 * sd1 + 1e-12));
    f[0] = maxd1; f[1] = maxd2; f[2] = s1 - s2; f[3] = sd1;
    f[4] = mres; f[5] = xres; f[6] = ac; f[7] = mx - mn;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || memcmp(wb, "RES", 3) != 0 || wb[3] != 0x31) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t F = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t C = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    if (F != NF || C < 1 || C > 256 || nw != 12 + 8L * (2 * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 12), *sd = mu + F, *W = sd + F, *b = W + (long)F * C;
    int d = 64; /* fixed window size of the task card */
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double f[NF];
        compute_feats(xi, d, f);
        double s[256], best;
        int bc = 0;
        for (int c = 0; c < C; c++) {
            double z = b[c];
            for (int j = 0; j < NF; j++) z += ((f[j] - mu[j]) / sd[j]) * W[(long)j * C + c];
            s[c] = z;
            if (c == 0 || z > best) { best = z; bc = c; }
        }
        unsigned char out = (unsigned char)bc;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```