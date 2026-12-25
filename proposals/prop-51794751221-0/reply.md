```hypothesis
Family: label-feat — a feature-engineered logistic detector ("deriv" family). Instead of learning from raw bytes
alone, we map each 64-sample window to its raw standardized bytes PLUS 14 physics-motivated features that
directly encode the three injected anomaly types: max |first/second difference| and max |y - 3-tap moving
average| (spikes), a CUSUM-style max split-point mean shift and half-window mean/std contrasts (level shift),
and second-difference RMS relative to signal RMS plus lag-1 autocorrelation (frequency change). A plain L2
logistic model over these (Adam, fixed seed) should separate the 10% anomalous windows far better than
label-linear's raw-byte table, because the informative statistics are handed to it rather than learned.
Failure mode: if the checker's anomalies are not captured by these statistics (e.g. subtle phase shifts only),
dev accuracy will land at or below the label-linear score (~0.90 majority floor) and the family should be dropped.
Cost per item is tiny: O(d) feature computation, one 78-dim dot product, no tables.
```

```python
"""label-feat: feature-engineered logistic detector for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features: raw bytes (standardized) + 14 engineered statistics targeting spikes, level shifts and frequency
changes. L2 logistic regression, Adam lr 1e-2, minibatch 64, epochs min(100, ceil(600000/n)).
Weights format: int32 magic 0x46453131, F, 0, 0; float32 mu[F], sd[F], w[F], bias."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100
MAGIC = 0x46453131


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats_block(X):
    """X: (n, d) uint8 -> (n, 14) float64 engineered features."""
    y = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = y.shape
    d1 = np.diff(y, axis=1)
    d2 = np.diff(y, axis=1, n=2)
    c = np.cumsum(y, axis=1)
    tot = c[:, -1:]
    t = np.arange(8, 57)
    left = c[:, t - 1] / t
    right = (tot - c[:, t - 1]) / (d - t)
    cusum = np.abs(right - left).max(axis=1)
    m3 = y[:, 1:-1] - (y[:, :-2] + y[:, 1:-1] + y[:, 2:]) / 3.0
    a, b = y[:, :-1], y[:, 1:]
    ac = (((a - a.mean(axis=1, keepdims=True)) * (b - b.mean(axis=1, keepdims=True))).mean(axis=1)
          / (a.std(axis=1) * b.std(axis=1) + 1e-9))
    s1, s2 = y[:, :32].std(axis=1), y[:, 32:].std(axis=1)
    F = np.column_stack([
        np.abs(d1).max(axis=1),
        np.abs(d2).max(axis=1),
        cusum,
        np.sqrt((d2 ** 2).mean(axis=1)) / (y.std(axis=1) + 1e-6),
        np.sqrt((d1 ** 2).mean(axis=1)),
        y.std(axis=1),
        y.mean(axis=1),
        np.abs(y[:, 32:].mean(axis=1) - y[:, :32].mean(axis=1)),
        np.abs(m3).max(axis=1),
        ac,
        s1,
        s2,
        np.abs(s2 - s1),
        y.max(axis=1) - y.min(axis=1),
    ])
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)
    E = feats_block(X)
    Zraw = np.concatenate([X.astype(np.float64), E], axis=1)
    mu, sd = Zraw.mean(0), Zraw.std(0)
    sd[sd < 1e-9] = 1.0
    Z = ((Zraw - mu) / sd).astype(np.float32)
    n, F = Z.shape
    W = np.zeros((F, C), np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            g = sg(z @ W + b1)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, F, 0, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W[:, 1].astype("<f4").tobytes() + b1.astype("<f4").tobytes()[4:8]
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-feat: feature-engineered logistic detector. ./infer weights.bin in.rec N
 * Input records are d bytes; output is one byte, 1 if score > 0 else 0 (binary tasks).
 * Weights: int32 magic 0x46453131, F, 0, 0; float32 mu[F], sd[F], w[F], bias. */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

#define NE 14

/* engineered features; must match train.py feats_block exactly */
static void engineered(const unsigned char *xb, int d, double *e) {
    double y[512];
    for (int i = 0; i < d; i++) y[i] = (double)xb[i] * (8.0 / 255.0) - 4.0;
    double my = 0.0;
    for (int i = 0; i < d; i++) my += y[i];
    my /= d;
    double vy = 0.0;
    for (int i = 0; i < d; i++) vy += (y[i] - my) * (y[i] - my);
    vy /= d;
    double sy = sqrt(vy);
    double m1 = 0, m2 = 0;
    for (int i = 0; i < d; i++) { m1 += y[i]; m2 += y[i] * y[i]; }
    m1 /= d; m2 /= d;
    /* d1, d2 */
    double maxa1 = 0, maxa2 = 0, sd1 = 0, sd2 = 0;
    for (int i = 0; i + 1 < d; i++) {
        double v = y[i + 1] - y[i];
        if (fabs(v) > maxa1) maxa1 = fabs(v);
        sd1 += v * v;
    }
    sd1 /= (d - 1);
    for (int i = 0; i + 2 < d; i++) {
        double v = y[i + 2] - 2 * y[i + 1] + y[i];
        if (fabs(v) > maxa2) maxa2 = fabs(v);
        sd2 += v * v;
    }
    sd2 /= (d - 2);
    /* cusum max split mean shift, t in 8..56 */
    double c = 0, cus = 0;
    double run = 0;
    for (int t = 1; t <= 56; t++) {
        run += y[t - 1];
        if (t >= 8) {
            double left = run / t, right = (m1 * d - run) / (d - t);
            double v = fabs(right - left);
            if (v > cus) cus = v;
        }
    }
    (void)c;
    /* max |y - 3-tap mean| interior */
    double maxm = 0;
    for (int i = 1; i + 1 < d; i++) {
        double v = fabs(y[i] - (y[i - 1] + y[i] + y[i + 1]) / 3.0);
        if (v > maxm) maxm = v;
    }
    /* lag-1 autocorrelation */
    double ma = 0, mb = 0;
    int nd = d - 1;
    for (int i = 0; i < nd; i++) { ma += y[i]; mb += y[i + 1]; }
    ma /= nd; mb /= nd;
    double num = 0, va = 0, vb = 0;
    for (int i = 0; i < nd; i++) {
        num += (y[i] - ma) * (y[i + 1] - mb);
        va += (y[i] - ma) * (y[i] - ma);
        vb += (y[i + 1] - mb) * (y[i + 1] - mb);
    }
    va /= nd; vb /= nd;
    double ac = num / nd / (sqrt(va) * sqrt(vb) + 1e-9);
    /* half-window stats */
    double h1 = 0, h2 = 0;
    for (int i = 0; i < 32; i++) h1 += y[i];
    for (int i = 32; i < d; i++) h2 += y[i];
    h1 /= 32.0; h2 /= (double)(d - 32);
    double v1 = 0, v2 = 0;
    for (int i = 0; i < 32; i++) v1 += (y[i] - h1) * (y[i] - h1);
    for (int i = 32; i < d; i++) v2 += (y[i] - h2) * (y[i] - h2);
    v1 /= 32.0; v2 /= (double)(d - 32);
    double mn = y[0], mx = y[0];
    for (int i = 1; i < d; i++) { if (y[i] < mn) mn = y[i]; if (y[i] > mx) mx = y[i]; }
    e[0] = maxa1;
    e[1] = maxa2;
    e[2] = cus;
    e[3] = sqrt(sd2) / (sy + 1e-6);
    e[4] = sqrt(sd1);
    e[5] = sy;
    e[6] = my;
    e[7] = fabs(h2 - h1);
    e[8] = maxm;
    e[9] = ac;
    e[10] = sqrt(v1);
    e[11] = sqrt(v2);
    e[12] = fabs(sqrt(v2) - sqrt(v1));
    e[13] = mx - mn;
    (void)m2;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46453131) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1];
    if (F < 1 || nw != 16 + 4L * (3 * (long)F + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + F;
    const float *w = sd + F;
    float biasf;
    memcpy(&biasf, w + F, 4);
    double bias = biasf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out1;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        int d = (int)k;
        if (d < 3 || d != F - NE) { fprintf(stderr, "item %ld is %u bytes, expected d=%d\n", i, k, F - NE); return 3; }
        double z[512 + NE];
        for (int j = 0; j < d; j++) z[j] = ((double)xi[j] - mu[j]) / (sd[j] > 0 ? sd[j] : 1.0f);
        double e[NE];
        engineered(xi, d, e);
        for (int j = 0; j < NE; j++) z[d + j] = (e[j] - mu[d + j]) / (sd[d + j] > 0 ? sd[d + j] : 1.0f);
        double s = bias;
        for (int j = 0; j < F; j++) s += w[j] * z[j];
        out1 = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out1, 1);
    }
    return 0;
}
```