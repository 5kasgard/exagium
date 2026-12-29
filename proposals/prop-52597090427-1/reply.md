```hypothesis
Family: statfeat-mlp — a two-layer MLP over 16 hand-crafted temporal statistics of the 64-byte window (mean, std, max residual after a 5-tap moving average, max second difference, max 8-vs-8 split mean gap, max step, zero crossings and lag-1/lag-4 autocorrelation per half, per-half std, max |x−mean|, mean |diff|). Rationale: the three anomaly types are exactly what these statistics separate — spikes blow up the moving-average residual and second difference, level shifts blow up the split-mean gap, frequency changes shift half-wise autocorrelation/zero crossings. Features are computed in plain C (O(d) work), so cost per item should be a few thousand instructions with accuracy near the feature-based front (~0.98). Failure mode: if the statistics don't separate frequency changes well, accuracy will sit near 0.96 or below; if a statistic is mismatched between numpy and C, run-and-score will fail outright.
```
```python
"""statfeat-mlp: 2-layer MLP over 16 temporal statistics of a fixed-size byte window.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Weights: int32 magic 0x31464631, d, NF, H, C; float32 mu[NF], sd[NF], W1[NF*H], b1[H], W2[H*C], b2[C].
Feature order (see feats()): mean, std, max-ma5-residual, max second diff, max 8v8 split gap,
max step, zc half1, zc half2, ac1 half1, ac1 half2, ac4 half1, ac4 half2, std half1, std half2,
max |x-mean|, mean |diff|."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
EPS = 1e-12


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    n, d = X.shape
    m = X.mean(1, keepdims=True)
    c = X - m
    f = [m[:, 0], X.std(1)]
    ma = np.zeros((n, d)); cnt = np.zeros(d)
    for off in range(-2, 3):
        lo, hi = max(0, -off), min(d, d - off)
        ma[:, lo:hi] += X[:, lo + off:hi + off]
        cnt[lo:hi] += 1
    f.append(np.abs(X - ma / cnt).max(1))
    f.append(np.abs(X[:, 2:] - 2 * X[:, 1:-1] + X[:, :-2]).max(1))
    cs = np.cumsum(X, 1)
    t = np.arange(8, d - 7)
    A = (cs[:, t - 1] - (cs[:, t - 9] if t[0] >= 9 else 0)) / 8.0
    A = (cs[:, t - 1] - np.where(t >= 9, cs[:, np.maximum(t - 9, 0)], 0.0)) / 8.0
    B = (cs[:, t + 7] - cs[:, t - 1]) / 8.0
    f.append(np.abs(B - A).max(1))
    df = np.abs(np.diff(X, 1))
    f.append(df.max(1))
    x1, x2 = X[:, :d // 2], X[:, d // 2:]
    c1 = x1 - x1.mean(1, keepdims=True)
    c2 = x2 - x2.mean(1, keepdims=True)
    f.append(((c1[:, :-1] * c1[:, 1:]) < 0).sum(1).astype(np.float64))
    f.append(((c2[:, :-1] * c2[:, 1:]) < 0).sum(1).astype(np.float64))
    for ch in (c1, c2):
        den = (ch * ch).sum(1) + EPS
        f.append((ch[:, :-1] * ch[:, 1:]).sum(1) / den)
        f.append((ch[:, :-4] * ch[:, 4:]).sum(1) / den)
    f.append(x1.std(1))
    f.append(x2.std(1))
    f.append(np.abs(c).max(1))
    f.append(df.mean(1))
    return np.stack(f, 1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    nf = F.shape[1]
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    n = Z.shape[0]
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
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            S = h @ W2 + b2
            S = S - S.max(1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                mo, v = state[i]
                mo *= 0.9; mo += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (mo / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<5i", 0x31464631, d, nf, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* statfeat-mlp: ./infer weights.bin in.rec N
 * 16 temporal statistics per record, standardized, one ReLU layer, argmax. See train.py for format. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EPS 1e-12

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 || memcmp(wb, "AFF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[5];
    memcpy(hd, wb, 20);
    int d = hd[1], nf = hd[2], H = hd[3], C = hd[4];
    if (d < 8 || d > 65536 || nf != 16 || H < 1 || H > 4096 || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    long need = 20 + 4L * (2 * nf + (long)nf * H + H + (long)H * C + C);
    if (nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 20), *sd = mu + nf;
    const float *W1 = sd + nf, *b1 = W1 + (long)nf * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *xd = malloc(sizeof(double) * d), *ma = malloc(sizeof(double) * d), *cs = malloc(sizeof(double) * (d + 1));
    float *fv = malloc(sizeof(float) * nf), *hh = malloc(sizeof(float) * H), *ss = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double m = 0;
        for (int j = 0; j < d; j++) { xd[j] = xi[j]; m += xd[j]; }
        m /= d;
        double var = 0, mxres = 0, mxd2 = 0, mxstep = 0, mxabs = 0, mdiff = 0;
        for (int j = 0; j < d; j++) {
            xd[j] -= m; var += xd[j] * xd[j];
            if (fabs(xd[j]) > mxabs) mxabs = fabs(xd[j]);
            ma[j] = 0; int lo = j - 2 < 0 ? 0 : j - 2, hi = j + 2 > d - 1 ? d - 1 : j + 2;
            for (int q = lo; q <= hi; q++) ma[j] += xd[q];
            ma[j] /= hi - lo + 1;
            double r = fabs(xd[j] - ma[j]);
            if (r > mxres) mxres = r;
            if (j >= 2) {
                double d2 = fabs(xd[j] - 2 * xd[j - 1] + xd[j - 2]);
                if (d2 > mxd2) mxd2 = d2;
            }
            if (j >= 1) {
                double st = fabs(xd[j] - xd[j - 1]);
                if (st > mxstep) mxstep = st;
                mdiff += st;
            }
        }
        mdiff /= d - 1;
        double stdv = sqrt(var / d);
        cs[0] = 0;
        for (int j = 0; j < d; j++) cs[j + 1] = cs[j] + xd[j] + m; /* raw sums */
        double mxsplit = 0;
        for (int t = 8; t + 8 <= d; t++) {
            double A = (cs[t] - cs[t - 8]) / 8.0, B = (cs[t + 8] - cs[t]) / 8.0;
            double g = fabs(B - A);
            if (g > mxsplit) mxsplit = g;
        }
        int h1 = d / 2, h2 = d - h1;
        double m1 = cs[h1] / h1, m2 = (cs[d] - cs[h1]) / h2;
        int zc1 = 0, zc2 = 0;
        double n1 = 0, n4 = 0, dn1 = 0, v1 = 0, n1b = 0, n4b = 0, dn1b = 0, v2 = 0;
        for (int j = 0; j < h1; j++) {
            double c1 = xd[j] , p1 = j ? xd[j - 1] - m1 : 0; c1 -= m1;
            if (j && c1 * p1 < 0) zc1++;
            v1 += c1 * c1;
            if (j + 1 < h1) n1 += c1 * (xd[j + 1] - m1);
            if (j + 4 < h1) n4 += c1 * (xd[j + 4] - m1);
        }
        dn1 = v1 + EPS;
        for (int j = 0; j < h2; j++) {
            double c2 = xd[h1 + j] - m2, p2 = j ? xd[h1 + j - 1] - m2 : 0;
            if (j && c2 * p2 < 0) zc2++;
            v2 += c2 * c2;
            if (j + 1 < h2) n1b += c2 * (xd[h1 + j + 1] - m2);
            if (j + 4 < h2) n4b += c2 * (xd[h1 + j + 4] - m2);
        }
        dn1b = v2 + EPS;
        double sd1 = sqrt(v1 / h1), sd2 = sqrt(v2 / h2);
        double f[16] = {m, stdv, mxres, mxd2, mxsplit, mxstep, (double)zc1, (double)zc2,
                        n1 / dn1, n1b / dn1b, n4 / dn1, n4b / dn1b, sd1, sd2, mxabs, mdiff};
        for (int j = 0; j < nf; j++) fv[j] = (float)((f[j] - mu[j]) / sd[j]);
        for (int u = 0; u < H; u++) {
            float a = b1[u];
            for (int j = 0; j < nf; j++) a += fv[j] * W1[(long)j * H + u];
            hh[u] = a > 0.0f ? a : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float s = b2[c];
            for (int u = 0; u < H; u++) s += hh[u] * W2[(long)u * C + c];
            ss[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (ss[c] > ss[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```