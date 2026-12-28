```hypothesis
Family: label-handfeat-glm — a generalized linear model over 13 hand-crafted statistical features of the 64-sample window (mean, sd, max deviation from a centered 5-tap moving average, max/mean absolute first differences, max absolute second difference, roughness of each half, lag-1 autocorrelation of each half, max split-mean difference, count of |z|>2.5, max block-mean deviation), standardized, then softmax logistic regression (Adam, weighted positive class).
Why: the three anomaly types (spike, level shift, frequency change) are each directly captured by one or two of these features (second difference / movavg deviation for spikes, split-mean and block means for level shifts, roughness and autocorrelation asymmetry for frequency changes), while byte-level linear models must waste capacity rediscovering them. 13 features also make inference ~10x cheaper per item than the table/MLP families.
Falsification: if dev accuracy of this family is not above label-linear's on this card (or at least equal at clearly lower ns/item), the features do not separate the anomaly types better than raw-byte tables and the family should be dropped.
```

```python
"""label-handfeat-glm: softmax logistic regression over hand-crafted anomaly features.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 7, single thread)
Features (float64, computed identically in infer.c): see FEATS doc in code.
Weights format: int32 magic 0x48464731, F, C, 0; float32 mu[F], sd[F], W[F*C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 7, 0.05, 1e-4, 64, 300000, 150
POS_W = 2.0
F = 13


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(V):
    """V: (n,64) float64 decoded sample values. Returns (n,F) float64."""
    n, d = V.shape
    z = (n, 1)
    mean = V.mean(axis=1)
    sd = V.std(axis=1)
    out = [mean, sd]
    # max |v - centered moving average (width 5, clamped edges)|
    c = np.concatenate([np.zeros((n, 1)), np.cumsum(V, axis=1)], axis=1)  # (n,65)
    i = np.arange(d)
    lo = np.maximum(0, i - 2)
    hi = np.minimum(d, i + 3)
    ma = (c[:, hi] - c[:, lo]) / (hi - lo)
    out.append(np.abs(V - ma).max(axis=1))
    d1 = np.diff(V, axis=1)              # (n,63)
    d2 = np.diff(V, 2, axis=1)           # (n,62)
    out.append(np.abs(d1).max(axis=1))
    out.append(np.abs(d1).mean(axis=1))
    out.append(np.abs(d2).max(axis=1))
    h = d // 2
    out.append(np.abs(d1[:, :h - 1]).mean(axis=1))   # roughness first half
    out.append(np.abs(d1[:, h:]).mean(axis=1))       # roughness second half

    def lagcorr(a, b):
        x, y = V[:, a:b], V[:, a + 1:b + 1]
        xm = x - x.mean(axis=1, keepdims=True)
        ym = y - y.mean(axis=1, keepdims=True)
        num = (xm * ym).sum(axis=1)
        den = np.sqrt((xm * xm).sum(axis=1) * (ym * ym).sum(axis=1)) + 1e-12
        return num / den
    out.append(lagcorr(0, h))
    out.append(lagcorr(h, d))
    # max |mean prefix - mean suffix| over splits t=8..56
    t = np.arange(8, d - 7)
    m1 = c[:, t] / t
    m2 = (c[:, d] - c[:, t]) / (d - t)
    out.append(np.abs(m1 - m2).max(axis=1))
    out.append(((V - mean[:, None]) > 2.5 * sd[:, None]).sum(axis=1).astype(np.float64))
    bm = V.reshape(n, d // 8, 8).mean(axis=2)
    out.append(np.abs(bm - mean[:, None]).max(axis=1))
    return np.stack(out, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    V = X.astype(np.float64) / 32.0 - 4.0
    Fv = features(V)
    n = Fv.shape[0]
    mu = Fv.mean(axis=0)
    sdv = Fv.std(axis=0)
    sdv[sdv == 0.0] = 1.0
    Z = ((Fv - mu) / sdv).astype(np.float64)
    rng = np.random.default_rng(SEED)
    W = np.zeros((F, C))
    b = np.zeros(C)
    sw = np.where(y == 1, POS_W, 1.0)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            zb, yy, wb = Z[idx], y[idx], sw[idx]
            S = zb @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            P *= wb[:, None]
            gW = Z[idx].T @ P / wb.sum() + L2 * W
            gb = P.sum(axis=0) / wb.sum()
            t += 1
            for p, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x48464731, F, C, 0)
    out += mu.astype("<f4").tobytes() + sdv.astype("<f4").tobytes()
    out += W.astype("<f4").T.reshape(-1).astype("<f4").tobytes()  # W[F*C] row-major j-major? store W[j*C+c]
    # reshape above gives W.T flattened = C-major; we want index j*C+c, so flatten W directly:
    out = struct.pack("<4i", 0x48464731, F, C, 0)
    out += mu.astype("<f4").tobytes() + sdv.astype("<f4").tobytes()
    out += W.reshape(-1).astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-handfeat-glm inference: ./infer weights.bin in.rec N
 * Recomputes the 13 hand-crafted features per 64-byte window (mirroring train.py),
 * standardizes, applies a linear softmax head, writes the argmax class byte per record.
 * Weights: int32 magic 0x48464731, F, C, 0; float32 mu[F], sd[F], W[F*C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 13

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

static void features(const unsigned char *xb, double *f) {
    double v[D], c[D + 1], d1[D - 1], d2[D - 2];
    double sum = 0.0, sq = 0.0;
    for (int i = 0; i < D; i++) {
        v[i] = xb[i] / 32.0 - 4.0;
        sum += v[i]; sq += v[i] * v[i];
    }
    double mean = sum / D;
    double var = sq / D - mean * mean;
    if (var < 0.0) var = 0.0;
    double sd = sqrt(var);
    c[0] = 0.0;
    for (int i = 0; i < D; i++) c[i + 1] = c[i] + v[i];
    f[0] = mean; f[1] = sd;
    double mx = 0.0;
    for (int i = 0; i < D; i++) {
        int lo = i - 2 < 0 ? 0 : i - 2, hi = i + 3 > D ? D : i + 3;
        double m = (c[hi] - c[lo]) / (hi - lo);
        double a = fabs(v[i] - m);
        if (a > mx) mx = a;
    }
    f[2] = mx;
    for (int i = 0; i < D - 1; i++) d1[i] = v[i + 1] - v[i];
    for (int i = 0; i < D - 2; i++) d2[i] = v[i + 2] - 2.0 * v[i + 1] + v[i];
    mx = 0.0; double s1 = 0.0;
    for (int i = 0; i < D - 1; i++) { double a = fabs(d1[i]); if (a > mx) mx = a; s1 += a; }
    f[3] = mx; f[4] = s1 / (D - 1);
    mx = 0.0;
    for (int i = 0; i < D - 2; i++) { double a = fabs(d2[i]); if (a > mx) mx = a; }
    f[5] = mx;
    int h = D / 2;
    s1 = 0.0;
    for (int i = 0; i < h - 1; i++) s1 += fabs(d1[i]);
    f[6] = s1 / (h - 1);
    s1 = 0.0;
    for (int i = h; i < D - 1; i++) s1 += fabs(d1[i]);
    f[7] = s1 / (D - 1 - h);
    /* lag-1 autocorrelation of each half */
    for (int half = 0; half < 2; half++) {
        double sx = 0, sy = 0;
        for (int i = half * h; i < half * h + h; i++) { sx += v[i]; sy += v[i + 1]; }
        double xm = sx / h, ym = sy / h, num = 0, dxx = 0, dyy = 0;
        for (int i = half * h; i < half * h + h; i++) {
            double a = v[i] - xm, b2 = v[i + 1] - ym;
            num += a * b2; dxx += a * a; dyy += b2 * b2;
        }
        f[8 + half] = num / (sqrt(dxx * dyy) + 1e-12);
    }
    mx = 0.0;
    for (int t = 8; t <= D - 8; t++) {
        double m1 = c[t] / t, m2 = (c[D] - c[t]) / (D - t);
        double a = fabs(m1 - m2);
        if (a > mx) mx = a;
    }
    f[10] = mx;
    int cnt = 0;
    for (int i = 0; i < D; i++) if (v[i] - mean > 2.5 * sd) cnt++;
    f[11] = (double)cnt;
    mx = 0.0;
    for (int blk = 0; blk < D / 8; blk++) {
        double bs = 0.0;
        for (int i = blk * 8; i < blk * 8 + 8; i++) bs += v[i];
        double a = fabs(bs / 8.0 - mean);
        if (a > mx) mx = a;
    }
    f[12] = mx;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x48464731) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != NF || C != 2 || nw != 16 + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double f[NF];
        features(xi, f);
        double s[2] = {b[0], b[1]};
        for (int j = 0; j < F; j++) {
            double z = (f[j] - (double)mu[j]) / (double)sd[j];
            s[0] += (double)W[(long)j * C + 0] * z;
            s[1] += (double)W[(long)j * C + 1] * z;
        }
        unsigned char best = 0;
        if (s[1] > s[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```