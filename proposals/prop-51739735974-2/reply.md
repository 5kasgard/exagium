```hypothesis
Family: label-anomfeat — a hand-crafted feature + logistic-regression detector specialized for the
anomaly card (windows of 64 quantized sinusoid samples; anomalies are spike / level shift / frequency change).
Per window we compute F physical features: spike score (max second-difference), level shift
(mean(second half) - mean(first half)), max deviation from the running linear predictor,
difference of first-difference variance between halves (frequency change), regression slope,
residual RMS after de-trending, and range. A standardized multinomial logistic model on these should
beat the per-byte linear table, because the anomalies are defined by local dynamics, not per-byte
marginals, and 10% positives on 4000 windows is enough to fit ~10 parameters well.
Cost per item is O(d) float ops (a few hundred), far below the 64x2 table lookups + dot products of
label-linear per hidden unit, and similar to label-linear-linear.
Failure mode: if dev accuracy of the feature model is <= label-linear's or the features don't
separate (e.g. quantized noise swamps the second differences), the family does not help.
```
```python
"""label-anomfeat: hand-crafted anomaly features + multinomial logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Weights format: int32 magic 0x414E4631, F features, C classes; float32 mu[F], sd[F], W[F][C], b[C].
Features (computed on bytes b, decoded v = (b+4)/8*255/255 -> use raw byte values, monotone):
 f0 max |b[i]-b[i-1]|/1 (jump)
 f1 max |2b[i]-b[i-1]-b[i+1]| (spike curvature)
 f2 max |b[i] - (b[i-1]+b[i+1])/2| sign-kept abs (same as f1; instead: max |b[i]-min(nb)| )
 f2 mean(b[32:]) - mean(b[:32]) (level shift)
 f3 max over i of |b[i] - (b[i-4]+b[i+4])/2| (wide spike / shift onset)
 f4 |mean first-diff second half - mean first-diff first half| (frequency change proxy)
 f5 std of first-diff second half - std first-diff first half
 f6 regression slope of b on i
 f7 residual RMS after removing best-fit line
 f8 range = max-min
"""
import json, struct, sys

import numpy as np

SEED, LR, L2, EPOCHS = 1, 0.05, 1e-3, 400


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = X.astype(np.float64)
    n, d = X.shape
    f = np.zeros((n, 9))
    dif = np.abs(np.diff(X, axis=1))
    f[:, 0] = dif.max(axis=1)
    f[:, 1] = np.abs(2 * X[:, 1:-1] - X[:, :-2] - X[:, 2:]).max(axis=1)
    f[:, 2] = X[:, 32:].mean(axis=1) - X[:, :32].mean(axis=1)
    wide = np.abs(X[:, 4:-4] - (X[:, :-8] + X[:, 8:]) / 2.0)
    f[:, 3] = wide.max(axis=1)
    d1 = np.diff(X, axis=1)
    m1, m2 = d1[:, :d // 2 - 1].mean(axis=1), d1[:, d // 2:].mean(axis=1)
    s1 = d1[:, :d // 2 - 1].std(axis=1)
    s2 = d1[:, d // 2:].std(axis=1)
    f[:, 4] = np.abs(m2 - m1)
    f[:, 5] = s2 - s1
    t = np.arange(d, dtype=np.float64)
    tc = t - t.mean()
    slope = (X * tc).sum(axis=1) / (tc * tc).sum()
    f[:, 6] = slope
    fit = slope[:, None] * tc
    f[:, 7] = np.sqrt(((X - fit) ** 2).mean(axis=1))
    f[:, 8] = X.max(axis=1) - X.min(axis=1)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    n, k = Z.shape
    Zc = np.concatenate([Z, np.ones((n, 1))], axis=1)
    rng = np.random.default_rng(SEED)
    Wb = np.zeros((k + 1, C))
    Y = np.eye(C)[y]
    for ep in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, 64):
            idx = order[s:s + 64]
            S = Zc[idx] @ Wb
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            G = (P - Y[idx]) / len(idx)
            Gw = Zc[idx].T @ G + L2 * np.concatenate([Wb[:-1], np.zeros((1, C))])
            Wb -= LR * Gw
    out = struct.pack("<4i", 0x414E4631, k, C, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += Wb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anomfeat: ./infer weights.bin in.rec N
 * Recomputes the 9 hand-crafted features per 64-byte window and applies the trained
 * linear model. Weights: int32 magic 0x414E4631, F, C, unused; float32 mu[F], sd[F], W[F][C], b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXF 16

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
    float *wf = (float *)slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = ((int32_t *)wf)[0], F = ((int32_t *)wf)[1], C = ((int32_t *)wf)[2];
    if (magic != 0x414E4631 || F < 1 || F > MAXF || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * F + (long)F * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = wf + 4, *sd = mu + F, *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float v[4096];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *bi = next_rec(x, nx, &pos, &k);
        long d = k;
        if (d < 16 || d > 4096) { fprintf(stderr, "item %ld bad length %u\n", i, k); return 3; }
        double f[MAXF];
        double jump = 0, curv = 0, wide = 0;
        for (long j = 1; j < d; j++) { double a = bi[j] - bi[j - 1]; if (a < 0) a = -a; if (a > jump) jump = a; }
        for (long j = 1; j + 1 < d; j++) {
            double a = 2.0 * bi[j] - bi[j - 1] - bi[j + 1];
            if (a < 0) a = -a; if (a > curv) curv = a;
        }
        double m1 = 0, m2 = 0, h = d / 2;
        for (long j = 0; j < h; j++) m1 += bi[j];
        for (long j = h; j < d; j++) m2 += bi[j];
        double shift = m2 / (d - h) - m1 / h;
        for (long j = 4; j + 4 < d; j++) {
            double a = bi[j] - (bi[j - 4] + bi[j + 4]) / 2.0;
            if (a < 0) a = -a; if (a > wide) wide = a;
        }
        double md1 = 0, md2 = 0; long n1 = h - 1, n2 = d - h - 1;
        for (long j = 0; j < n1; j++) md1 += (double)bi[j + 1] - bi[j];
        for (long j = h; j + 1 < d; j++) md2 += (double)bi[j + 1] - bi[j];
        md1 /= n1; md2 /= n2;
        double s1 = 0, s2 = 0;
        for (long j = 0; j < n1; j++) { double a = (double)bi[j + 1] - bi[j] - md1; s1 += a * a; }
        for (long j = h; j + 1 < d; j++) { double a = (double)bi[j + 1] - bi[j] - md2; s2 += a * a; }
        s1 = sqrt(s1 / n1); s2 = sqrt(s2 / n2);
        double tmean = 0;
        for (long j = 0; j < d; j++) tmean += bi[j];
        tmean /= d;
        double tc = -(d - 1) / 2.0, tcs = 0, xtc = 0;
        for (long j = 0; j < d; j++) { tcs += tc * tc; xtc += (bi[j] - tmean) * tc; tc += 1.0; }
        double slope = xtc / tcs;
        double res = 0, mn = bi[0], mx = bi[0];
        tc = -(d - 1) / 2.0;
        for (long j = 0; j < d; j++) {
            double r = bi[j] - tmean - slope * tc;
            res += r * r;
            if (bi[j] < mn) mn = bi[j];
            if (bi[j] > mx) mx = bi[j];
            tc += 1.0;
        }
        double rrms = sqrt(res / d);
        f[0] = jump; f[1] = curv; f[2] = shift; f[3] = wide;
        f[4] = md2 - md1; f[5] = s2 - s1; f[6] = slope; f[7] = rrms; f[8] = mx - mn;
        double s[256], best;
        int bestd = 0;
        for (int c = 0; c < C; c++) {
            double sc = b[c];
            for (int j = 0; j < F; j++) sc += (f[j] - mu[j]) / sd[j] * W[(long)j * C + c];
            s[c] = sc;
            if (c == 0 || sc > best) { best = sc; bestd = c; }
        }
        unsigned char o = (unsigned char)bestd;
        fwrite(&o, 1, 1, stdout);
        (void)v;
    }
    return 0;
}
```