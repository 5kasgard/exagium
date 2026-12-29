```hypothesis
Family: label-featlog — hand-crafted signal-anomaly features (spike residual vs moving average, max second difference, CUSUM level-shift score, half-window mean/std/zero-crossing/autocorrelation asymmetries, range) feeding a standardized L2 logistic regression trained with deterministic full-batch gradient descent.
Why: anomalies here are generative (injected spike, +6sd level shift, frequency change), so detectors matched to those mechanisms share invariances a per-byte table linear model must learn from scratch; 4000 samples is plenty for ~12 features, and inference is ~64 adds + a 12-dot product, cheaper per item than the 64x256 table lookup.
A result showing it does not work: dev accuracy at or below label-linear's (or below the 0.895 majority floor implies failure), meaning the injected anomaly types are not captured by these statistics.
```

```python
"""label-featlog: hand-crafted anomaly features + L2 logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features are computed on dequantized samples y = v*8/255 - 4 (inverse of (x+4)/8*255):
max|y-ma5|, max|2nd diff|, half-mean diff, max|1st diff|, |half std(d1) diff|,
|half zero-crossing-rate diff|, max|y-ma9|, std(y), range, |half mean(d1) diff|,
half lag-1 autocorr diff, max split CUSUM mean shift.
weights.bin: int32 magic 0x41464C31, int32 d, int32 F, float32 mu[F], sd[F], w[F], b."""
import json, struct, sys
import numpy as np

SEED, ITERS, LR, L2, POS_W = 1, 6000, 1.0, 1e-3, 9.0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    y = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    d1 = np.diff(y, axis=1)
    d2 = np.diff(y, 2, axis=1)
    cs = np.cumsum(np.pad(y, ((0, 0), (1, 0))), axis=1)
    ma5 = (cs[:, 5:] - cs[:, :-5]) / 5.0
    r5 = np.abs(y[:, 2:-2] - ma5).max(1)
    ma9 = (cs[:, 9:] - cs[:, :-9]) / 9.0
    r9 = np.abs(y[:, 4:-4] - ma9).max(1)
    h = 32
    m1, m2 = y[:, :h].mean(1), y[:, h:].mean(1)
    s1, s2 = d1[:, :h].std(1), d1[:, h:].std(1)
    z1 = (np.diff(np.sign(d1[:, :31]), axis=1) != 0).mean(1)
    z2 = (np.diff(np.sign(d1[:, 32:]), axis=1) != 0).mean(1)
    md1a, md1b = d1[:, :h].mean(1), d1[:, h:].mean(1)

    def ac(seg):
        c = seg - seg.mean(1, keepdims=True)
        return (c[:, :-1] * c[:, 1:]).sum(1) / ((c * c).sum(1) + 1e-9)

    acd = ac(y[:, :31]) - ac(y[:, 32:])
    cus = np.zeros(len(y))
    for t in range(8, 56):
        cus = np.maximum(cus, np.abs(y[:, :t].mean(1) - y[:, t:].mean(1)))
    return np.column_stack([r5, np.abs(d2).max(1), m2 - m1, np.abs(d1).max(1),
                            np.abs(s1 - s2), np.abs(z1 - z2), r9, y.std(1),
                            y.max(1) - y.min(1), np.abs(md1a - md1b), acd, cus])


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    n = len(y)
    sw = np.where(y > 0, POS_W, 1.0)
    sw /= sw.sum()
    rng = np.random.default_rng(SEED)
    w = rng.normal(0, 0.01, F.shape[1])
    b = 0.0
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = p - y
        gw = Z.T @ (sw * g) / n + L2 * w
        gb = (sw * g).sum() / n
        w -= LR * gw
        b -= LR * gb
    out = struct.pack("<3i", 0x41464C31, d, F.shape[1])
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlog: ./infer weights.bin in.rec N
 * Recomputes the training features per 64-sample record and thresholds a logistic model.
 * Format: int32 magic 0x41464C31, int32 d, int32 F, float32 mu[F], sd[F], w[F], b. */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

#define MAXD 4096
static float feat[MAXF_];
#define MAXF 64
static float ft[MAXF];

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x31 || wb[1] != 0x4C || wb[2] != 0x46 || wb[3] != 0x41) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t d, F;
    memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4);
    if (d < 8 || d > MAXD || F < 1 || F > MAXF ||
        nw != 12L + 4L * (3 * F + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12), *sd = mu + F, *w = sd + F;
    float b; memcpy(&b, w + F, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float y[MAXD], d1[MAXD], d2[MAXD], ma[MAXD];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int32_t)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        const unsigned char *r = x + pos + 4; pos += 4 + k;
        for (int j = 0; j < d; j++) y[j] = r[j] * 8.0f / 255.0f - 4.0f;
        for (int j = 0; j < d - 1; j++) d1[j] = y[j + 1] - y[j];
        for (int j = 0; j < d - 2; j++) d2[j] = d1[j + 1] - d1[j];
        int h = d / 2;
        /* moving averages and residuals */
        double cs[MAXD + 1]; cs[0] = 0;
        for (int j = 0; j < d; j++) cs[j + 1] = cs[j] + y[j];
        float r5 = 0, r9 = 0;
        for (int j = 2; j <= d - 3; j++) {
            float m = (float)((cs[j + 3] - cs[j - 2]) / 5.0);
            float e = fabsf(y[j] - m); if (e > r5) r5 = e;
        }
        for (int j = 4; j <= d - 5; j++) {
            float m = (float)((cs[j + 5] - cs[j - 4]) / 9.0);
            float e = fabsf(y[j] - m); if (e > r9) r9 = e;
        }
        float maxd2 = 0, maxd1 = 0;
        for (int j = 0; j < d - 2; j++) if (fabsf(d2[j]) > maxd2) maxd2 = fabsf(d2[j]);
        for (int j = 0; j < d - 1; j++) if (fabsf(d1[j]) > maxd1) maxd1 = fabsf(d1[j]);
        double m1 = 0, m2 = 0, md1a = 0, md1b = 0, v = 0;
        for (int j = 0; j < h; j++) { m1 += y[j]; md1a += d1[j]; }
        for (int j = h; j < d; j++) { m2 += y[j]; md1b += d1[j - 1]; }
        m1 /= h; m2 /= d - h; md1a /= h; md1b /= d - h - 1;
        for (int j = 0; j < d; j++) v += (y[j] - (m1 + m2) / 2) * (y[j] - (m1 + m2) / 2);
        float stdy = (float)sqrt(v / d);
        float s1 = 0, s2 = 0;
        for (int j = 0; j < h && j < d - 1; j++) s1 += (d1[j] - md1a) * (d1[j] - md1a);
        for (int j = h; j < d - 1; j++) s2 += (d1[j] - md1b) * (d1[j] - md1b);
        s1 = (float)(h > 1 ? sqrt(s1 / (h - 1)) : 0);
        s2 = (float)(d - 1 - h > 1 ? sqrt(s2 / (d - h - 2)) : 0);
        int zc1 = 0, zc2 = 0;
        for (int j = 0; j + 1 < h; j++) if ((d1[j] > 0) != (d1[j + 1] > 0)) zc1++;
        for (int j = h; j + 1 < d - 1; j++) if ((d1[j] > 0) != (d1[j + 1] > 0)) zc2++;
        float z1 = (float)zc1 / (h - 1 > 0 ? h - 1 : 1), z2 = (float)zc2 / (d - 2 - h > 0 ? d - 2 - h : 1);
        /* lag-1 autocorr per half */
        double c1[MAXD], c2[MAXD], n1 = 0, dn1 = 0, n2 = 0, dn2 = 0;
        for (int j = 0; j < h; j++) c1[j] = y[j] - m1;
        for (int j = h; j < d; j++) c2[j - h] = y[j] - m2;
        for (int j = 0; j + 1 < h; j++) { n1 += c1[j] * c1[j + 1]; dn1 += c1[j] * c1[j]; }
        for (int j = 0; j + 1 < d - h; j++) { n2 += c2[j] * c2[j + 1]; dn2 += c2[j] * c2[j]; }
        float ac1 = (float)(n1 / (dn1 + 1e-9)), ac2 = (float)(n2 / (dn2 + 1e-9));
        float cus = 0;
        for (int t = 8; t <= d - 8; t++) {
            double a = 0, bb = 0;
            for (int j = 0; j < t; j++) a += y[j];
            for (int j = t; j < d; j++) bb += y[j];
            float e = (float)fabs(a / t - bb / (d - t));
            if (e > cus) cus = e;
        }
        float ymin = y[0], ymax = y[0];
        for (int j = 1; j < d; j++) { if (y[j] < ymin) ymin = y[j]; if (y[j] > ymax) ymax = y[j]; }
        ft[0] = r5; ft[1] = maxd2; ft[2] = (float)(m2 - m1); ft[3] = maxd1;
        ft[4] = fabsf(s1 - s2); ft[5] = fabsf(z1 - z2); ft[6] = r9; ft[7] = stdy;
        ft[8] = ymax - ymin; ft[9] = fabsf((float)md1a - (float)md1b);
        ft[10] = ac1 - ac2; ft[11] = cus;
        double s = b;
        for (int j = 0; j < F; j++) s += w[j] * ((ft[j] - mu[j]) / sd[j]);
        unsigned char cls = s > 0.0 ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```