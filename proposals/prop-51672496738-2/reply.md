```hypothesis
Family: label-anomfeat — hand-crafted anomaly-statistics features + logistic regression (a "feature detector" family, distinct from tables/trees/knn/ngram/wisard).
Rationale: the three anomaly types (point spike, level shift, frequency change) are each captured by a cheap scalar statistic of the 64-byte window — max second difference (spike), windowed-mean deviation and half-mean shift (level shift), half-variance ratio, lag-1 autocorrelation per half, and high/low-frequency energy ratio (frequency change). A linear model over ~11 such standardized features should separate the 10% anomalous windows far better than a per-byte linear table, which must learn position-coupled patterns from scratch, and inference costs ~100 flops/item instead of 64×256 table lookups.
Train: deterministic full-batch Adam logistic regression, no RNG. Weights: magic TAF1, mu/sd per feature, W[F][2], b[2].
Failure signature: dev accuracy at or below label-linear's would show the statistics miss the injected anomaly structure.
```
```python
"""label-anomfeat: hand-crafted anomaly statistics + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG, single thread)
Features per fixed-size byte window (see feats()). Standardized by train mean/sd, then softmax logistic
regression, full-batch Adam, fixed iterations (deterministic).
weights.bin: int32 magic 0x54414631 ("TAF1"), int32 d, F, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as eps_np

import numpy as np  # noqa: E402  (import order kept simple below)

eps = 1e-12
LR, ITERS, L2 = 0.05, 4000, 1e-3
MAGIC = 0x54414631


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    """X: (n, L) float64 raw byte values -> (n, F) float64 feature matrix."""
    n, L = X.shape
    H = max(1, L // 2)
    m = X.mean(axis=1, keepdims=True)
    s = X.std(axis=1) + eps
    F = []
    # 0: max |second difference| (spike)
    if L >= 3:
        d2 = np.abs(X[:, 2:] - 2 * X[:, 1:-1] + X[:, :-2]).max(axis=1)
    else:
        d2 = np.zeros(n)
    F.append(d2)
    # 1: max |first difference| (spike / edge of shift)
    F.append(np.abs(np.diff(X, axis=1)).max(axis=1) if L >= 2 else np.zeros(n))
    # 2: max deviation of 8-sample window mean from global mean (level shift)
    w = 8
    if L >= w:
        c = np.cumsum(X, axis=1)
        wm = (c[:, w - 1:] - np.concatenate([np.zeros((n, 1)), c[:, :-w]], axis=1)) / w
        F.append(np.abs(wm - m).max(axis=1))
    else:
        F.append(np.abs(X - m).max(axis=1))
    # 3: second-half mean minus first-half mean
    F.append(X[:, H:].mean(axis=1) - X[:, :H].mean(axis=1))
    # 4: second-half std / first-half std
    s1 = X[:, :H].std(axis=1) + eps
    s2 = X[:, H:].std(axis=1) + eps
    F.append(s2 / s1)
    # 5: max |residual from linear trend|
    t = np.arange(L, dtype=np.float64)
    tc = t - t.mean()
    den = (tc * tc).sum() + eps
    slope = ((X - m) * tc).sum(axis=1) / den
    resid = X - m - slope[:, None] * tc
    F.append(np.abs(resid).max(axis=1))
    # 6/7: lag-1 autocorrelation per half (frequency change)
    def ac1(part):
        mm = part.mean(axis=1, keepdims=True)
        vv = ((part - mm) ** 2).sum(axis=1) + eps
        return ((part[:, 1:] - mm[:, 1:]) * (part[:, :-1] - mm[:, :-1])).sum(axis=1) / vv
    F.append(ac1(X[:, :H]))
    F.append(ac1(X[:, H:]))
    # 8: mean |first difference| (jaggedness)
    F.append(np.abs(np.diff(X, axis=1)).mean(axis=1) if L >= 2 else np.zeros(n))
    # 9: high-frequency energy ratio (2nd half / 1st half) after 1-2-1 smoothing
    if L >= 3:
        sm = (X[:, :-2] + 2 * X[:, 1:-1] + X[:, 2:]) / 4.0
        hi = X[:, 1:-1] - sm
        e1 = (hi[:, :max(1, H - 1)] ** 2).sum(axis=1) + eps
        e2 = (hi[:, max(1, H - 1):] ** 2).sum(axis=1) + eps
        F.append(e2 / e1)
    else:
        F.append(np.ones(n))
    # 10: max |value - mean| / sd (outlier scale)
    F.append(np.abs(X - m).max(axis=1) / s)
    return np.stack(F, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Zraw = feats(X)
    mu = Zraw.mean(axis=0)
    sd = Zraw.std(axis=0) + eps
    Z = (Zraw - mu) / sd
    n, F = Z.shape
    W = np.zeros((F, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.eye(C)[y]
    for t in range(1, ITERS + 1):
        logits = Z @ W + b
        logits -= logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(axis=0)
        for p, g, mm, vv in ((W, gW, mW, vW), (b, gb, mb, vb)):
            mm *= 0.9; mm += 0.1 * g
            vv *= 0.999; vv += 0.001 * g * g
            p -= LR * (mm / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, d, F, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anomfeat inference: ./infer weights.bin in.rec N
 * Recomputes the same window statistics as train.py's feats(), standardizes, linear score, argmax.
 * weights.bin: int32 magic TAF1, d, F, C; float32 mu[F], sd[F], W[F][C], b[C]. Output: one byte per record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXW 64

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

static double ybuf[MAXW], d1[MAXW], d2[MAXW], wm[MAXW], sm[MAXW], hi[MAXW];

static void compute_feats(const unsigned char *xb, int L, double *fv, int F) {
    int i, H = L / 2; if (H < 1) H = 1;
    double m = 0, s = 0;
    for (i = 0; i < L; i++) { ybuf[i] = (double)xb[i]; m += ybuf[i]; }
    m /= L;
    for (i = 0; i < L; i++) { double e = ybuf[i] - m; s += e * e; }
    s = sqrt(s / L) + 1e-12;
    int f = 0;
    /* 0 max |second difference| */
    double a = 0;
    for (i = 1; i + 1 < L; i++) { double v = fabs(ybuf[i + 1] - 2 * ybuf[i] + ybuf[i - 1]); if (v > a) a = v; }
    fv[f++] = a;
    /* 1 max |first difference|, 8 mean|first diff| */
    a = 0; double ad = 0;
    for (i = 1; i < L; i++) { double v = fabs(ybuf[i] - ybuf[i - 1]); if (v > a) a = v; ad += v; }
    fv[f++] = a;
    double f1max = a, f1mean = ad / (L > 1 ? L - 1 : 1);
    /* 2 max |8-window mean - global mean| */
    a = 0;
    if (L >= 8) {
        double c = 0; int j;
        for (j = 0; j < 8; j++) c += ybuf[j];
        for (j = 0; ; j++) {
            double v = fabs(c / 8.0 - m); if (v > a) a = v;
            if (j + 8 >= L) break;
            c += ybuf[j + 8] - ybuf[j];
        }
    } else {
        for (i = 0; i < L; i++) { double v = fabs(ybuf[i] - m); if (v > a) a = v; }
    }
    fv[f++] = a;
    /* 3 half-mean diff, 4 half-std ratio */
    double m1 = 0, m2 = 0, s1 = 0, s2 = 0;
    for (i = 0; i < H; i++) m1 += ybuf[i];
    m1 /= H;
    for (i = H; i < L; i++) m2 += ybuf[i];
    m2 /= (L - H);
    for (i = 0; i < H; i++) { double e = ybuf[i] - m1; s1 += e * e; }
    s1 = sqrt(s1 / H) + 1e-12;
    s2 = 0;
    for (i = H; i < L; i++) { double e = ybuf[i] - m2; s2 += e * e; }
    s2 = sqrt(s2 / (L - H)) + 1e-12;
    fv[f++] = m2 - m1;
    fv[f++] = s2 / s1;
    /* 5 max |linear-trend residual| */
    double tc = 0.0, den = 0.0, num = 0.0, tm = (L - 1) / 2.0;
    for (i = 0; i < L; i++) { double t = i - tm; tc += t * t; num += t * (ybuf[i] - m); }
    den = tc + 1e-12;
    double slope = num / den;
    a = 0;
    for (i = 0; i < L; i++) {
        double t = i - tm;
        double v = fabs(ybuf[i] - m - slope * t);
        if (v > a) a = v;
    }
    fv[f++] = a;
    /* 6/7 lag-1 autocorr per half */
    double mm = m1, vv = 0, cc = 0;
    for (i = 0; i < H; i++) { double e = ybuf[i] - mm; vv += e * e; }
    for (i = 1; i < H; i++) cc += (ybuf[i] - mm) * (ybuf[i - 1] - mm);
    fv[f++] = cc / (vv + 1e-12);
    mm = m2; vv = 0; cc = 0;
    for (i = H; i < L; i++) { double e = ybuf[i] - mm; vv += e * e; }
    for (i = H + 1; i < L; i++) cc += (ybuf[i] - mm) * (ybuf[i - 1] - mm);
    fv[f++] = cc / (vv + 1e-12);
    /* 8 mean |first difference| */
    fv[f++] = f1mean;
    /* 9 high-frequency energy ratio after 1-2-1 smoothing */
    double e1 = 0, e2 = 0;
    int hiN = L - 2, split = H - 1; if (split < 1) split = 1;
    for (i = 0; i < hiN; i++) {
        double smv = (ybuf[i] + 2 * ybuf[i + 1] + ybuf[i + 2]) / 4.0;
        double e = ybuf[i + 1] - smv;
        if (i < split) e1 += e * e; else e2 += e * e;
    }
    fv[f++] = (e2 + 1e-12) / (e1 + 1e-12);
    /* 10 max |value - mean| / sd */
    a = 0;
    for (i = 0; i < L; i++) { double v = fabs(ybuf[i] - m) / s; if (v > a) a = v; }
    fv[f++] = a;
    (void)d1; (void)d2; (void)wm; (void)sm; (void)hi; (void)f1max;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x54414631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d < 1 || d > MAXW || F < 1 || F > 256 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + F;
    const float *W = sd + F;
    const float *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double fv[256], sc[256];
    unsigned char ob[1] = {0};
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        compute_feats(xi, d, fv, F);
        for (int c = 0; c < C; c++) {
            double z = b[c];
            for (int j = 0; j < F; j++)
                z += W[(long)j * C + c] * (double)((fv[j] - (double)mu[j]) / (double)sd[j]);
            sc[c] = z;
        }
        int best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = c;
        ob[0] = (unsigned char)best;
        put_rec(stdout, ob, 1);
    }
    return 0;
}
```