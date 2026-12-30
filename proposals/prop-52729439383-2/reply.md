```hypothesis
Family: feat-logistic (statistical anomaly features + linear classifier), a new family distinct from label-linear's per-byte lookup tables.
Idea: injected anomalies in 64-sample quantized sinusoids have direct statistical signatures — spikes create extreme deviations from a moving average, level shifts create a first-half vs second-half mean gap, frequency changes change the periodogram shape. So train.py computes 13 cheap features per window (mean, std, max |residual from 5-sample moving average|, first/second-difference stats, level-shift gap, lag-1 autocorrelation, DFT peak fraction, second-peak ratio, high-frequency power fraction, max |value|, outlier count), z-scores them on train, and fits a deterministic L2 logistic regression with Adam. infer.c recomputes the features with precomputed cos/sin tables and applies the linear model — no per-byte tables, far fewer instructions than label-linear's 64x256 table walk, and features match the anomaly mechanisms better than raw pixel weights.
Prediction: dev accuracy above 0.975 at well under label-linear's cost (target <3000 instr/item, matching the 0.9785-at-7606 frontier point at ~1/3 the cost). Falsified if dev accuracy stays below label-linear's level (features too weak or mis-specified) — then the feature set, not the classifier, is the failure point.
```
```python
"""feat-logistic: statistical anomaly features + deterministic L2 logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (seed 1, single thread, stdlib+numpy)
Features per 64-byte window (bytes -> values v = x/255*8-4):
 0 mean, 1 std, 2 max|v - moving-average-5|, 3 mean|d1|, 4 max|d1|, 5 max|d2|,
 6 |mean(last quarter) - mean(first quarter)|, 7 lag-1 autocorr,
 8 top DFT power / total (k=1..8), 9 second-peak/top-peak ratio,
 10 high-frequency power fraction (k=4..8), 11 max|v|, 12 count(|z|>2.5).
Weights format: int32 magic 0x41465231, d, F, C; float32 mu[F], sd[F], W[F*C] (feature-major), b[C]."""
import json, struct, sys

import numpy as np

SEED, STEPS, LR, L2 = 1, 1500, 0.05, 1e-3
MAGIC = 0x41465231


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(V):
    n, d = V.shape
    mean = V.mean(1)
    sd = V.std(1)
    sdc = np.maximum(sd, 1e-6)
    # moving average width 5, edge-clamped
    pad = np.pad(V, ((0, 0), (2, 2)), mode="edge")
    c = np.cumsum(pad, axis=1)
    ma = (c[:, 4:] - c[:, :-4]) / 5.0
    maxres = np.abs(V - ma).max(1)
    d1 = np.diff(V, axis=1)
    d2 = np.diff(V, 2, axis=1)
    shift = np.abs(V[:, d - d // 4:].mean(1) - V[:, : d // 4].mean(1))
    vc = V - mean[:, None]
    ac1 = (vc[:, :-1] * vc[:, 1:]).sum(1) / np.maximum(sd * sd * (d - 1), 1e-9)
    k = np.arange(1, 9)
    ang = 2.0 * np.pi * np.outer(np.arange(d), k) / d
    P = (V @ np.cos(ang)) ** 2 + (V @ np.sin(ang)) ** 2  # (n,8)
    tot = P.sum(1) + 1e-9
    top = P.max(1)
    second = np.sort(P, 1)[:, -2]
    hf = P[:, 3:].sum(1) / tot
    maxabs = np.abs(V).max(1)
    cnt = (np.abs(vc) > 2.5 * sdc[:, None]).sum(1).astype(np.float64)
    return np.stack([mean, sd, maxres, np.abs(d1).mean(1), np.abs(d1).max(1),
                     np.abs(d2).max(1), shift, ac1, top / tot, second / (top + 1e-9),
                     hf, maxabs, cnt], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    V = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    F = features(V)
    n, fdim = F.shape
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((fdim, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(STEPS):
        s = Z @ W + b
        s -= s.max(1, keepdims=True)
        P = np.exp(s)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        t += 1
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, d, fdim, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* feat-logistic inference: ./infer weights.bin in.rec N
 * Recomputes the 13 statistical features per record and applies a linear model.
 * Weights: int32 magic 0x41465231, d, F, C; float32 mu[F], sd[F], W[F*C], b[C].
 * Output: one byte per record, the argmax class (first max wins). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXF 64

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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic; int d, F, C;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != 0x41465231 || d < 3 || F < 1 || F > MAXF || C < 1 || C > 256 ||
        nw != 16 + 4L * (3L * F + (long)F * C)) { fprintf(stderr, "bad weights\n"); return 3; }
    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + F;
    const float *W  = sd + F;
    const float *b2 = W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *v = malloc(sizeof(double) * d);
    double *ma = malloc(sizeof(double) * d);
    double *cs = malloc(sizeof(double) * 8 * d);   /* cos(2*pi*j*k/d) tables */
    for (int kk = 0; kk < 8; kk++)
        for (int j = 0; j < d; j++)
            cs[kk * d + j] = cos(2.0 * M_PI * j * (kk + 1) / d);
    double f[MAXF];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double mean = 0.0;
        for (int j = 0; j < d; j++) { v[j] = xi[j] / 255.0 * 8.0 - 4.0; mean += v[j]; }
        mean /= d;
        double var = 0.0;
        for (int j = 0; j < d; j++) { double e = v[j] - mean; var += e * e; }
        double sdv = sqrt(var / d);
        /* moving average width 5, edge-clamped */
        for (int j = 0; j < d; j++) {
            int lo = j - 2 < 0 ? 0 : j - 2, hi = j + 2 > d - 1 ? d - 1 : j + 2;
            double s = 0.0;
            for (int q = lo; q <= hi; q++) s += v[q];
            ma[j] = s / (hi - lo + 1);
        }
        double maxres = 0.0, maxabs = 0.0, cnt = 0.0;
        for (int j = 0; j < d; j++) {
            double r = fabs(v[j] - ma[j]); if (r > maxres) maxres = r;
            double a = fabs(v[j]); if (a > maxabs) maxabs = a;
            if (fabs(v[j] - mean) > 2.5 * (sdv > 1e-6 ? sdv : 1e-6)) cnt += 1.0;
        }
        double meand1 = 0.0, maxd1 = 0.0, maxd2 = 0.0;
        for (int j = 0; j < d - 1; j++) {
            double a = fabs(v[j + 1] - v[j]); meand1 += a; if (a > maxd1) maxd1 = a;
        }
        meand1 /= (d - 1);
        for (int j = 0; j < d - 2; j++) {
            double a = fabs(v[j + 2] - 2.0 * v[j + 1] + v[j]); if (a > maxd2) maxd2 = a;
        }
        int q = d / 4;
        double shift = 0.0;
        if (q >= 1) {
            double s1 = 0.0, s2 = 0.0;
            for (int j = 0; j < q; j++) s1 += v[j];
            for (int j = d - q; j < d; j++) s2 += v[j];
            shift = fabs(s2 / q - s1 / q);
        }
        double ac1 = 0.0;
        if (sdv > 1e-9) {
            double s = 0.0;
            for (int j = 0; j < d - 1; j++) s += (v[j] - mean) * (v[j + 1] - mean);
            ac1 = s / (sdv * sdv * (d - 1));
        }
        double P[8], tot = 0.0, top = 0.0, second = 0.0, hf = 0.0;
        for (int kk = 0; kk < 8; kk++) {
            double re = 0.0, im = 0.0;
            const double *ct = cs + kk * d;
            for (int j = 0; j < d; j++) { re += v[j] * ct[j]; im += v[j] * sin(2.0 * M_PI * j * (kk + 1) / d); }
            P[kk] = re * re + im * im; tot += P[kk];
        }
        for (int kk = 0; kk < 8; kk++) {
            if (P[kk] > top) { second = top; top = P[kk]; }
            else if (P[kk] > second) second = P[kk];
        }
        for (int kk = 3; kk < 8; kk++) hf += P[kk];
        f[0] = mean; f[1] = sdv; f[2] = maxres; f[3] = meand1; f[4] = maxd1; f[5] = maxd2;
        f[6] = shift; f[7] = ac1; f[8] = top / (tot + 1e-9); f[9] = second / (top + 1e-9);
        f[10] = hf / (tot + 1e-9); f[11] = maxabs; f[12] = cnt;
        for (int c = 0; c < F && 0; c++) {} /* no-op */
        double sc[256]; int best = 0;
        for (int c = 0; c < C; c++) {
            double s = b2[c];
            for (int j = 0; j < F; j++) {
                double sdd = sd[j] > 0.0f ? sd[j] : 1.0f;
                s += ((f[j] - mu[j]) / sdd) * W[(long)j * C + c];
            }
            sc[c] = s;
            if (s > sc[best]) best = c;
        }
        unsigned char ob = (unsigned char)best;
        put_rec(stdout, &ob, 1);
    }
    return 0;
}
```