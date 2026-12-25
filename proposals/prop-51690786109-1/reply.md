```hypothesis
Family: label-anofeat — a fixed bank of interpretable per-window anomaly statistics (mean, spread, largest and second-largest neighbor-residual spike score, half-mean difference, change in lag-1 autocorrelation between halves, max/mean absolute first difference, second-difference energy, min, max) fed to a multinomial logistic regression.
Why: the card says anomalies are exactly three mechanisms — an injected ±8 sd spike (huge neighbor-residual), a +6 sd level shift (half-mean difference), a frequency change (autocorrelation/second-difference shift) — on top of smooth noisy sinusoids. Linear models on raw bytes must learn these implicitly from 4000 samples; direct features expose them linearly separably, so accuracy should beat label-linear, and inference is ~15 arithmetic passes over 64 bytes, likely cheaper than the 64×256×2 table lookups of label-linear.
Falsification: if dev accuracy of this family does not exceed the label-linear dev accuracy (or match it at lower ns/item), the feature bank is not capturing the generators and the family should be dropped.
```
```python
"""label-anofeat: hand-crafted per-window anomaly statistics + multinomial logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features are computed on x = byte*(8/255)-4 (inverse of the card's byte encoding).
Weights: int32 magic 0x31544146, nf, C, d; float32 mu[nf], sd[nf], W[nf*C], b[C]."""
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
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = x.shape
    half = d // 2
    f = [x.mean(1), x.std(1)]
    r = np.zeros_like(x)
    r[:, 1:-1] = x[:, 1:-1] - (x[:, :-2] + x[:, 2:]) / 2.0
    a = np.sort(np.abs(r), axis=1)
    f.append(a[:, -1])
    f.append(a[:, -2])
    f.append(x[:, :half].mean(1) - x[:, half:].mean(1))

    def ac(z):
        z = z - z.mean(1, keepdims=True)
        return (z[:, :-1] * z[:, 1:]).sum(1) / ((z * z).sum(1) + 1e-12)
    f.append(ac(x[:, :half]) - ac(x[:, half:]))
    df = np.diff(x, axis=1)
    f.append(np.abs(df).max(1))
    f.append(np.abs(df).mean(1))
    d2 = np.diff(x, 2, axis=1)
    f.append(np.sqrt((d2 * d2).mean(1)))
    f.append(x.max(1))
    f.append(x.min(1))
    return np.stack(f, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = feats(X)
    nf = F.shape[1]
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    rng = np.random.default_rng(SEED)
    W = np.zeros((nf, C))
    b = np.zeros(C)
    m = [np.zeros_like(W), np.zeros_like(b), np.zeros_like(W), np.zeros_like(b)]
    t = 0
    idx_all = np.arange(len(y))
    for _ in range(EPOCHS):
        order = rng.permutation(len(y))
        for s in range(0, len(y), 256):
            idx = order[s:s + 256]
            z, yy = Z[idx], y[idx]
            S = z @ W + b
            S -= S.max(1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            P /= len(yy)
            gW = z.T @ P + L2 * W
            gb = P.sum(0)
            t += 1
            for i, g in enumerate((gW, gb)):
                m[2 * i] = 0.9 * m[2 * i] + 0.1 * g
                m[2 * i + 1] = 0.999 * m[2 * i + 1] + 0.001 * g * g
                upd = LR * (m[2 * i] / (1 - 0.9 ** t)) / (np.sqrt(m[2 * i + 1] / (1 - 0.999 ** t)) + 1e-8)
                if i == 0:
                    W -= upd
                else:
                    b -= upd
    out = struct.pack("<4i", 0x31544146, nf, C, d)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes the anomaly-feature bank per record (must mirror train.py) and applies a linear classifier.
 * Weights: int32 magic 0x31544146, nf, C, d; float32 mu[nf], sd[nf], W[nf*C], b[C]. Output: one byte per record. */
#include <math.h>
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

#define NF 12

static void compute_feats(const unsigned char *rec, int d, double *f) {
    double *x = malloc(sizeof(double) * d);
    for (int i = 0; i < d; i++) x[i] = rec[i] * (8.0 / 255.0) - 4.0;
    int half = d / 2;
    double mean = 0, var = 0;
    for (int i = 0; i < d; i++) mean += x[i];
    mean /= d;
    for (int i = 0; i < d; i++) var += (x[i] - mean) * (x[i] - mean);
    var /= d;
    /* neighbor residuals */
    double *r = malloc(sizeof(double) * d);
    r[0] = r[d - 1] = 0;
    for (int i = 1; i < d - 1; i++) r[i] = fabs(x[i] - (x[i - 1] + x[i + 1]) / 2.0);
    double top1 = 0, top2 = 0;
    for (int i = 0; i < d; i++) {
        if (r[i] > top1) { top2 = top1; top1 = r[i]; }
        else if (r[i] > top2) top2 = r[i];
    }
    double m1 = 0, m2 = 0;
    for (int i = 0; i < half; i++) m1 += x[i];
    for (int i = half; i < d; i++) m2 += x[i];
    m1 /= half; m2 /= (d - half);
    /* lag-1 autocorrelation per half */
    double a1 = 0, a2 = 0, n1 = 0, d1 = 0, n2 = 0, d2 = 0;
    for (int i = 0; i < half; i++) a1 += x[i];
    a1 /= half;
    for (int i = half; i < d; i++) a2 += x[i];
    a2 /= (d - half);
    for (int i = 0; i + 1 < half; i++) { n1 += (x[i] - a1) * (x[i + 1] - a1); d1 += (x[i] - a1) * (x[i] - a1); }
    d1 += (x[half - 1] - a1) * (x[half - 1] - a1);
    for (int i = half; i + 1 < d; i++) { n2 += (x[i] - a2) * (x[i + 1] - a2); d2 += (x[i] - a2) * (x[i] - a2); }
    d2 += (x[d - 1] - a2) * (x[d - 1] - a2);
    double ac1 = n1 / (d1 + 1e-12), ac2 = n2 / (d2 + 1e-12);
    double dfmax = 0, dfsum = 0;
    for (int i = 0; i + 1 < d; i++) {
        double v = fabs(x[i + 1] - x[i]);
        if (v > dfmax) dfmax = v;
        dfsum += v;
    }
    dfsum /= (d - 1);
    double d2sum = 0;
    for (int i = 0; i + 2 < d; i++) { double v = x[i + 2] - 2 * x[i + 1] + x[i]; d2sum += v * v; }
    double d2rms = sqrt(d2sum / (d - 2));
    double mx = x[0], mn = x[0];
    for (int i = 1; i < d; i++) { if (x[i] > mx) mx = x[i]; if (x[i] < mn) mn = x[i]; }
    f[0] = mean; f[1] = sqrt(var); f[2] = top1; f[3] = top2;
    f[4] = m1 - m2; f[5] = ac1 - ac2; f[6] = dfmax; f[7] = dfsum;
    f[8] = d2rms; f[9] = mx; f[10] = mn; f[11] = 0;
    /* feature 11 unused (pad to NF=12); drop by setting weight-space guard below */
    free(x); free(r);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || memcmp(wb, "FAT1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nf, C, d;
    memcpy(&nf, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&d, wb + 12, 4);
    if (nf != NF || C < 1 || C > 256 || d < 8) { fprintf(stderr, "bad weights header\n"); return 3; }
    if (nw != 16 + 4L * (2L * nf + (long)nf * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16), *sd = mu + nf;
    const float *W = sd + nf, *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * NF);
    double *s = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *rec = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        compute_feats(rec, d, f);
        for (int c = 0; c < C; c++) {
            double z = b[c];
            for (int j = 0; j < NF; j++) {
                double sdv = sd[j] > 0 ? sd[j] : 1.0;
                z += W[(long)j * C + c] * ((f[j] - mu[j]) / sdv);
            }
            s[c] = z;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```