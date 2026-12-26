```hypothesis
Family: label-resid — a handcrafted "anomaly residual" feature model. The three injected anomaly types
(spike, level shift, frequency change) each leave a signature in simple robust statistics of a 64-sample
smooth sinusoid: huge second differences (spike), front/back mean gap (shift), and changes in local
oscillation rate / first-difference spread (frequency change). I compute 10 such features per window and
fit a single L2-regularized logistic layer (Adam, deterministic) on them.
Why it should do well: the anomalies are large (+-8 sd spike, +6 sd shift), so residual features are far
more discriminative than per-byte linear tables, which must learn the smooth-sine manifold implicitly;
it should beat label-linear accuracy at much lower inference cost (10 features, ~10 mults per item).
Failure mode: if the checker's anomalies are subtler than the card states, or frequency changes don't
show in zero-crossing/diff-spread features, dev accuracy will fall to the majority floor (~0.90) and this
family should be dropped.
```

```python
"""label-resid: handcrafted anomaly-residual features + logistic layer for the anomaly card.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, stdlib+numpy, single thread)
Features (on decoded samples x = b*8/255 - 4):
  1 max|2nd diff|  2 mean|2nd diff|  3 max|1st diff|  4 mean|1st diff|
  5 |mean(last16)-mean(first16)|  6 |mean(second half)-mean(first half)|
  7 max|x_t - moving-average-5|  8 |zero-crossing count 2nd half - 1st half|
  9 std(x)  10 std(1st diff)
Weights format: int32 magic 0x52455331, int32 nf; float32 mean[nf], sd[nf], w[nf], bias. Byte output = (w.z+b > 0)."""
import json, struct, sys
import numpy as np

SEED = 1
ITERS, LR, L2 = 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(np.frombuffer(data, np.uint8, k, i + 4))
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    m16a = x[:, :16].mean(1)
    m16b = x[:, -16:].mean(1)
    mh1 = x[:, :32].mean(1)
    mh2 = x[:, 32:].mean(1)
    c = np.cumsum(x, axis=1)
    ma5 = (c[:, 4:] - np.concatenate([np.zeros((x.shape[0], 1)), c[:, :-5]], axis=1)) / 5.0
    resid = np.abs(x[:, 2:-2] - ma5[:, 1:-1]).max(1)
    signs = x > x.mean(1, keepdims=True)
    zc = np.abs(np.diff(signs.astype(np.int8), axis=1))
    zc1 = zc[:, :31].sum(1)
    zc2 = zc[:, 31:].sum(1)
    F = np.stack([
        np.abs(d2).max(1), np.abs(d2).mean(1), np.abs(d1).max(1), np.abs(d1).mean(1),
        np.abs(m16b - m16a), np.abs(mh2 - mh1), resid, np.abs(zc2 - zc1).astype(np.float64),
        x.std(1), d1.std(1),
    ], axis=1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.stack(records(sys.argv[2]))
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    nf = 10
    F = feats(X)
    mu, sd = F.mean(0), F.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    # balanced logistic regression, full-batch Adam
    npos, nneg = y.sum(), len(y) - y.sum()
    pw = min(4.0, (nneg / npos) if npos else 1.0)
    w = np.zeros(nf); b = 0.0
    sw = np.where(y > 0.5, pw, 1.0)
    swn = sw / sw.sum() * len(y)
    m = np.zeros(nf + 1); v = np.zeros(nf + 1)
    for t in range(1, ITERS + 1):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) * swn
        gw = Z.T @ g / len(y) + L2 * w
        gb = g.mean()
        gr = np.concatenate([gw, [gb]])
        m = 0.9 * m + 0.1 * gr
        v = 0.999 * v + 0.001 * gr * gr
        step = LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        w -= step[:nf]; b -= step[nf]
    out = struct.pack("<2i", 0x52455331, nf)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid infer: ./infer weights.bin in.rec N
 * Recomputes the 10 residual features (mirroring train.py) and outputs 1 byte: (w.z+b > 0).
 * Weights: int32 magic 0x52455331, int32 nf; float32 mean[nf], sd[nf], w[nf], bias. */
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

#define NF 10
#define D 64

static void features(const unsigned char *xi, double *F) {
    double x[D];
    for (int i = 0; i < D; i++) x[i] = xi[i] * (8.0 / 255.0) - 4.0;
    double d1[D - 1], sum = 0, sum2 = 0;
    for (int i = 0; i < D - 1; i++) { d1[i] = x[i + 1] - x[i]; sum += d1[i]; sum2 += d1[i] * d1[i]; }
    double m1 = 0, m2 = 0;
    for (int i = 0; i < 16; i++) m1 += x[i];
    for (int i = D - 16; i < D; i++) m2 += x[i];
    m1 /= 16; m2 /= 16;
    double h1 = 0, h2 = 0;
    for (int i = 0; i < 32; i++) h1 += x[i];
    for (int i = 32; i < D; i++) h2 += x[i];
    h1 /= 32; h2 /= 32;
    double maxr = 0;
    for (int i = 2; i < D - 2; i++) {
        double ma = (x[i - 2] + x[i - 1] + x[i] + x[i + 1] + x[i + 2]) / 5.0;
        double r = x[i] - ma; if (r < 0) r = -r;
        if (r > maxr) maxr = r;
    }
    int meand = 0; for (int i = 0; i < D; i++) meand += x[i];
    double meanx = meand / (double)D;
    double varx = 0;
    for (int i = 0; i < D; i++) { double t = x[i] - meanx; varx += t * t; }
    varx /= D;
    double maxd2 = 0, sumad2 = 0, maxd1 = 0, sumad1 = 0;
    int zc1 = 0, zc2 = 0;
    for (int i = 0; i < D - 2; i++) {
        double t = d1[i + 1] - d1[i]; if (t < 0) t = -t;
        if (t > maxd2) maxd2 = t; sumad2 += t;
    }
    for (int i = 0; i < D - 1; i++) {
        double t = d1[i]; if (t < 0) t = -t;
        if (t > maxd1) maxd1 = t; sumad1 += t;
        if (i < 31) { if ((x[i] > meanx) != (x[i + 1] > meanx)) zc1++; }
        else { if ((x[i] > meanx) != (x[i + 1] > meanx)) zc2++; }
    }
    double sdd1 = sum2 / (D - 1) - (sum / (D - 1)) * (sum / (D - 1));
    if (sdd1 < 0) sdd1 = 0;
    sdd1 = sqrt(sdd1);
    F[0] = maxd2;              F[1] = sumad2 / (D - 2);
    F[2] = maxd1;              F[3] = sumad1 / (D - 1);
    F[4] = m2 - m1; if (F[4] < 0) F[4] = -F[4];
    F[5] = h2 - h1; if (F[5] < 0) F[5] = -F[5];
    F[6] = maxr;
    F[7] = zc2 - zc1; if (F[7] < 0) F[7] = -F[7];
    F[8] = sqrt(varx);
    F[9] = sdd1;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = (unsigned char *)slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x31 || wb[1] != 0x53 || wb[2] != 0x45 || wb[3] != 0x52) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf;
    memcpy(&nf, wb + 4, 4);
    if (nf != NF || nw != 8 + 4L * (3 * nf + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + nf, *w = sd + nf;
    float bias; memcpy(&bias, w + nf, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, F);
        double s = bias;
        for (int j = 0; j < NF; j++) {
            double sdj = sd[j] < 1e-9f ? 1e-9f : sd[j];
            s += w[j] * ((F[j] - mu[j]) / sdj);
        }
        unsigned char out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```