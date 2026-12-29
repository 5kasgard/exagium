```hypothesis
Family: label-anofeat — a fixed 16-feature anomaly-feature extractor (level statistics, first/second
differences, segment mean split, zero-crossing rate, lag-1 autocorrelation, max deviation, tail-vs-head
mean shift) feeding a small L2-regularized logistic regression (Adam, class-weighted for the 10/90
imbalance). The three injected anomaly types are exactly what these features separate: spikes dominate
max|diff| and max|z|, level shifts dominate the half-mean difference, frequency changes dominate
zero-crossings/autocorrelation — signal a raw-byte linear model must rediscover pixel-by-pixel with
thousands of parameters, while this model has 16 weights, so it should beat label-linear on dev accuracy
at far lower train and per-item cost. Failure mode: if the checker's anomalies are only visible in the
full waveform shape (not in these statistics), dev accuracy will fall to the ~0.90 majority/linear band;
that result would show the feature set misses the anomaly geometry.
```

```python
"""label-anofeat: fixed anomaly-statistic features + logistic regression for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single process)
Features are handcrafted statistics of the raw byte window (no training data needed to define them);
training standardizes them with train-set mean/sd and fits softmax regression with Adam.
Weights format: int32 magic 0x31464E41, int32 F (n features), int32 C; float32 mu[F], sd[F],
W[F][C], b[C]."""
import json, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS, WPOS = 1, 0.05, 1e-4, 32, 200, 4.0


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(np.frombuffer(data, np.uint8, k, i + 4))
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64)
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    xm = x.mean(1, keepdims=True)
    z = x - xm
    v = (z * z).mean(1)
    a = x[:, : x.shape[1] // 2].mean(1)
    b = x[:, x.shape[1] // 2 :].mean(1)
    h = x.shape[1] // 2
    prod = z[:, :-1] * z[:, 1:]
    cross = (prod < 0).sum(1).astype(np.float64)
    den = (z[:, :-1] * z[:, :-1]).sum(1) + 1e-9
    F = np.stack(
        [
            xm[:, 0],
            np.sqrt(v),
            np.abs(d1).max(1),
            np.abs(d1).mean(1),
            b - a,
            x[:, h:].std(1),
            cross,
            np.abs(z).max(1),
            prod.sum(1) / den,
            np.abs(d2).mean(1),
            (z**4).mean(1) / (v * v + 1e-9),
            x[:, :h].max(1) - x[:, :h].min(1),
            x[:, h:].max(1) - x[:, h:].min(1),
            (np.abs(d1) > 30.0).sum(1).astype(np.float64),
            x[:, -16:].mean(1) - x[:, :16].mean(1),
            np.abs(d1[:, : h - 1]).mean(1) - np.abs(d1[:, h - 1 :]).mean(1),
        ],
        axis=1,
    )
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.stack(records(sys.argv[2]))
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    n, f = F.shape
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    rng = np.random.default_rng(SEED)
    W = np.zeros((f, C))
    b = np.zeros(C)
    sw = np.where(y == 0, 1.0, WPOS)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s : s + BATCH]
            zb, yy, wb = Z[idx], y[idx], sw[idx]
            S = zb @ W + b
            S = S - S.max(1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            P *= wb[:, None]
            P /= wb.sum()
            gW = zb.T @ P + L2 * W
            gb = P.sum(0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9**t)) / (np.sqrt(vW / (1 - 0.999**t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9**t)) / (np.sqrt(vb / (1 - 0.999**t)) + 1e-8)
    out = struct.pack("<3i", 0x31464E41, f, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes the same 16 fixed window statistics in double precision, z-scores them with the
 * training mean/sd stored in the weights, applies a linear softmax, and emits the argmax class.
 * Weights format (see train.py): int32 magic 0x31464E41, F, C; float32 mu[F], sd[F], W[F][C], b[C]. */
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

#define MAXF 16

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || memcmp(wb, "ANF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t F, C;
    memcpy(&F, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (F < 1 || F > MAXF || C < 1 || C > 256 ||
        nw != 12L + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        int d = (int)k;
        if (d < 8) { fprintf(stderr, "item %ld too short (%u)\n", i, k); return 3; }
        double v[MAXF], z[MAXF];
        int h = d / 2;
        double sum = 0, sumsq = 0;
        for (int j = 0; j < d; j++) { double t = xi[j]; sum += t; sumsq += t * t; }
        double mean = sum / d;
        double var = sumsq / d - mean * mean;
        if (var < 0) var = 0;
        double sdv = sqrt(var);
        /* f0 mean, f1 std */
        v[0] = mean; v[1] = sdv;
        /* differences */
        double maxad1 = 0, sumad1 = 0, sumad2 = 0, cnt30 = 0, sumad1a = 0, sumad1b = 0;
        double prev1 = 0, prev2 = 0;
        for (int j = 1; j < d; j++) {
            double dd = (double)xi[j] - xi[j - 1];
            double a = fabs(dd);
            if (a > maxad1) maxad1 = a;
            sumad1 += a;
            if (a > 30.0) cnt30 += 1.0;
            if (j < h) sumad1a += a; else sumad1b += a;
            if (j >= 2) {
                double d2 = dd - prev1;
                sumad2 += fabs(d2);
            }
            prev1 = dd;
        }
        (void)prev2;
        v[2] = maxad1;
        v[3] = sumad1 / (d - 1);
        /* segment means */
        double sa = 0, sb = 0;
        for (int j = 0; j < h; j++) sa += xi[j];
        for (int j = h; j < d; j++) sb += xi[j];
        sa /= h; sb /= (d - h);
        v[4] = sb - sa;
        /* second-half std */
        double s2 = 0, q2 = 0;
        for (int j = h; j < d; j++) { double t = xi[j]; s2 += t; q2 += t * t; }
        int nh = d - h;
        double m2 = s2 / nh, vr2 = q2 / nh - m2 * m2; if (vr2 < 0) vr2 = 0;
        v[5] = sqrt(vr2);
        /* zero crossings and lag-1 autocorrelation of (x - mean) */
        double cross = 0, prod = 0, e2 = 0;
        double prevz = xi[0] - mean;
        for (int j = 1; j < d; j++) {
            double zz = xi[j] - mean;
            if (zz * prevz < 0) cross += 1.0;
            prod += zz * prevz;
            e2 += zz * zz;
            prevz = zz;
        }
        v[6] = cross;
        v[8] = prod / (e2 + 1e-9);
        v[9] = sumad2 / (d - 2);
        /* max |z|, kurtosis */
        double maxz = 0, m4 = 0;
        for (int j = 0; j < d; j++) {
            double zz = xi[j] - mean;
            double az = fabs(zz);
            if (az > maxz) maxz = az;
            m4 += zz * zz * zz * zz;
        }
        v[7] = maxz;
        v[10] = (m4 / d) / (var * var + 1e-9);
        /* per-half range */
        double mna = xi[0], mxa = xi[0], mnb = xi[h], mxb = xi[h];
        for (int j = 1; j < h; j++) {
            if (xi[j] < mna) mna = xi[j];
            if (xi[j] > mxa) mxa = xi[j];
        }
        for (int j = h; j < d; j++) {
            if (xi[j] < mnb) mnb = xi[j];
            if (xi[j] > mxb) mxb = xi[j];
        }
        v[11] = mxa - mna;
        v[12] = mxb - mnb;
        v[13] = cnt30;
        /* tail vs head mean (last 16 vs first 16) */
        int t16 = d < 16 ? d : 16;
        double st = 0, sh = 0;
        for (int j = 0; j < t16; j++) sh += xi[j];
        for (int j = d - t16; j < d; j++) st += xi[j];
        v[14] = st / t16 - sh / t16;
        v[15] = sumad1a / (h > 1 ? h - 1 : 1) - sumad1b / ((d - h) > 1 ? (d - h) - 1 : 1);
        for (int f = 0; f < F; f++) z[f] = (v[f] - mu[f]) / (sd[f] != 0 ? sd[f] : 1.0f);
        int best = 0;
        double bs = -1e300;
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int f = 0; f < F; f++) s += z[f] * W[(long)f * C + c];
            if (s > bs) { bs = s; best = c; }
        }
        unsigned char out = (unsigned char)best;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```