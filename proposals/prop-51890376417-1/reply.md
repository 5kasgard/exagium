```hypothesis
Family: label-anofeat — deterministic structural anomaly features + multinomial logistic head.
Idea: all three injected anomaly types leave window-local signatures a per-byte linear model sees only weakly:
spikes -> max |z| and max deviation from a 5-sample median; level shifts -> max sliding-mean deviation and
max detrended cumulative sum; frequency changes -> ratio of second-difference std between window halves.
So compute 10 fixed features per 64-sample window (identical formulas in numpy float64 and C double),
standardize with training statistics, and fit softmax regression (Adam, no RNG).
Why it should win: it hard-codes the inductive bias the linear table family must learn from 4000 noisy examples,
so it should generalize better across phase/amplitude variation while inference stays O(64) per item.
Falsification: if dev accuracy of anofeat is <= label-linear's (or features collapse to majority-level),
the signature features do not separate the three anomaly types and the family fails.
```
```python
"""label-anofeat: structural anomaly features + logistic head for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features per window (decoded v = x*8/255 - 4, z-scored per window):
 0 max|z|; 1 max|z - med5(z)| (interior); 2 max|first diff|; 3 std of second differences;
 4 ratio of second-diff std between halves; 5 max|sliding mean(8)|; 6 max|detrended cumsum|/8;
 7 fraction |z|>2.5; 8 lag-1 autocorr of z; 9 max|second difference|.
Features are standardized with training mean/std (clip +-10) and fed to softmax regression
(full-batch Adam, 4000 steps, L2 1e-4). Weights file: b"AFT1", int32 nfeat, int32 C,
float32 mean[nf], float32 inv_sd[nf], float32 W[nf][C], float32 b[C]."""
import json, struct, sys

import numpy as np

NF = 10
STEPS, LR, L2 = 4000, 0.05, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = V.shape[0]
    mu = V.mean(1, keepdims=True)
    sd = V.std(1, keepdims=True) + 1e-9
    Z = (V - mu) / sd
    F = np.zeros((n, NF))
    F[:, 0] = np.abs(Z).max(1)
    stacks = np.stack([Z[:, 2 + k:62 + k] for k in range(5)], 0)
    med = np.median(stacks, 0)
    F[:, 1] = np.abs(Z[:, 2:62] - med).max(1)
    F[:, 2] = np.abs(np.diff(Z, axis=1)).max(1)
    S = Z[:, 2:] - 2.0 * Z[:, 1:63] + Z[:, :62]
    F[:, 3] = S.std(1)
    a = S[:, :31].std(1) + 1e-9
    b = S[:, 31:].std(1) + 1e-9
    F[:, 4] = np.maximum(a / b, b / a)
    c = np.cumsum(np.concatenate([np.zeros((n, 1)), Z], 1), 1)
    sm = (c[:, 8:] - c[:, :-8]) / 8.0
    F[:, 5] = np.abs(sm).max(1)
    cu = np.cumsum(Z, 1) - np.arange(1, 65)[None, :] / 64.0 * Z.sum(1, keepdims=True)
    F[:, 6] = np.abs(cu).max(1) / 8.0
    F[:, 7] = (np.abs(Z) > 2.5).mean(1)
    F[:, 8] = (Z[:, :-1] * Z[:, 1:]).mean(1)
    F[:, 9] = np.abs(S).max(1)
    return np.clip(F, -1e3, 1e3)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = features(X)
    gm = F.mean(0)
    gsd = F.std(0) + 1e-9
    Zf = np.clip((F - gm) / gsd, -10.0, 10.0)
    n = Zf.shape[0]
    W = np.zeros((NF, C))
    bias = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(bias); vb = np.zeros_like(bias)
    Y = np.eye(C)[y]
    for t in range(1, STEPS + 1):
        S = Zf @ W + bias
        S -= S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gW = Zf.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        bias -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = (b"AFT1" + struct.pack("<2i", NF, C)
           + gm.astype("<f4").tobytes() + (1.0 / gsd).astype("<f4").tobytes()
           + W.astype("<f4").tobytes() + bias.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes the 10 structural features per 64-byte record in double, standardizes with stored
 * mean/inv-sd (clip +-10), applies linear softmax scores, argmax (first max wins).
 * Weights: magic "AFT1", int32 nfeat, int32 C, f32 mean[nf], f32 inv_sd[nf], f32 W[nf][C], f32 b[C]. */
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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double sd_of(const double *v, int n) {
    double m = 0.0;
    for (int i = 0; i < n; i++) m += v[i];
    m /= n;
    double s = 0.0;
    for (int i = 0; i < n; i++) { double d = v[i] - m; s += d * d; }
    return sqrt(s / n);
}

#define D 64
#define NF 10

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || memcmp(wb, "AFT1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nf, C;
    memcpy(&nf, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (nf != NF || C < 2 || C > 256 ||
        nw != 12 + 4L * ((long)nf + nf + (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *gm = (const float *)(wb + 12);
    const float *isd = gm + nf;
    const float *W = isd + nf;
    const float *bias = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[D], z[D], S[D - 2], w5[5], sm8, cu;
    double f[NF], zf[NF], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double m = 0.0;
        for (int j = 0; j < D; j++) { v[j] = xi[j] * (8.0 / 255.0) - 4.0; m += v[j]; }
        m /= D;
        double s = 0.0;
        for (int j = 0; j < D; j++) { double d = v[j] - m; s += d * d; }
        s = sqrt(s / D) + 1e-9;
        for (int j = 0; j < D; j++) z[j] = (v[j] - m) / s;
        f[0] = 0.0;
        for (int j = 0; j < D; j++) { double a = fabs(z[j]); if (a > f[0]) f[0] = a; }
        f[1] = 0.0;
        for (int j = 2; j < D - 2; j++) {
            memcpy(w5, z + j - 2, 5 * sizeof(double));
            qsort(w5, 5, sizeof(double), cmpd);
            double a = fabs(z[j] - w5[2]);
            if (a > f[1]) f[1] = a;
        }
        f[2] = 0.0;
        for (int j = 0; j + 1 < D; j++) {
            double a = fabs(z[j + 1] - z[j]);
            if (a > f[2]) f[2] = a;
        }
        for (int j = 0; j + 2 < D; j++) S[j] = z[j + 2] - 2.0 * z[j + 1] + z[j];
        f[3] = sd_of(S, D - 2);
        double a1 = sd_of(S, 31) + 1e-9, a2 = sd_of(S + 31, 31) + 1e-9;
        double r1 = a1 / a2, r2 = a2 / a1;
        f[4] = r1 > r2 ? r1 : r2;
        double cs = 0.0, base = z[0] + z[1] + z[2] + z[3] + z[4] + z[5] + z[6] + z[7];
        sm8 = base / 8.0;
        for (int j = 8; j < D; j++) {
            cs += z[j] - z[j - 8];
            double t = (base + cs) / 8.0;
            if (fabs(t) > fabs(sm8)) sm8 = t;
        }
        f[5] = fabs(sm8);
        double tot = 0.0;
        for (int j = 0; j < D; j++) tot += z[j];
        cu = 0.0;
        f[6] = 0.0;
        for (int j = 0; j < D; j++) {
            cu += z[j];
            double t = cu - (double)(j + 1) / 64.0 * tot;
            double a = fabs(t) / 8.0;
            if (a > f[6]) f[6] = a;
        }
        int cnt = 0;
        for (int j = 0; j < D; j++) if (fabs(z[j]) > 2.5) cnt++;
        f[7] = (double)cnt / D;
        double ac = 0.0;
        for (int j = 0; j + 1 < D; j++) ac += z[j] * z[j + 1];
        f[8] = ac / (D - 1);
        f[9] = 0.0;
        for (int j = 0; j + 2 < D; j++) {
            double a = fabs(S[j]);
            if (a > f[9]) f[9] = a;
        }
        for (int j = 0; j < NF; j++) {
            double t = (f[j] - (double)gm[j]) * (double)isd[j];
            if (t > 10.0) t = 10.0;
            if (t < -10.0) t = -10.0;
            zf[j] = t;
        }
        for (int c = 0; c < C; c++) {
            double t = (double)bias[c];
            for (int j = 0; j < NF; j++) t += zf[j] * (double)W[(long)j * C + c];
            sc[c] = t;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```