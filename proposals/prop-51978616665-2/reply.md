```hypothesis
Family: label-handres — hand-crafted residual features + weighted logistic regression.
The anomalies are defined by construction: an isolated spike shows up as a large deviation from a
local neighbourhood average, a level shift as a large half-to-half mean difference, and a frequency
change as inflated second-difference energy. A linear model on raw bytes (label-linear) must learn
these shapes from data; here they are computed directly, so an 8-feature logistic model should
reach higher accuracy at far lower inference cost (8 features vs 64*256 table lookups).
Risk: if the injected anomalies are shaped unlike these statistics (e.g. smooth, low-amplitude), the
model collapses toward majority and clearly loses to label-linear on dev — that outcome refutes it.
Training is deterministic (no RNG), fixed epochs, stdlib+numpy only; weights are a small fixed-size
blob validated by infer.c, which recomputes the identical features in C.
```

```python
"""label-handres: hand-crafted residual features + weighted logistic regression for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed-free, single thread)
Features (on dequantized samples y = b*8/255 - 4, d=64):
  r[i] = y[i] - mean(neighbours within +-2, excluding i)
  d2[i] = y[i+1] - 2*y[i] + y[i-1]
  f1 max|r|, f2 mean|r|, f3 sd(r), f4 count(|r| > 4*sd(r)+0.25),
  f5 |mean(y[32:])-mean(y[:32])|, f6 sd(d2), f7 max|d2|, f8 mean|d2|
Weighted logistic regression (positive weight WP) on standardized features, full-batch Adam,
L2 1e-4, 800 epochs. Weights file: int32 magic 0x46525331, nf; float32 mu[nf], sd[nf], W[nf], b."""
import json, struct, sys

import numpy as np

EPOCHS, LR, L2, WP, MAGIC = 800, 0.05, 1e-4, 4.0, 0x46525331


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    y = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    n, d = y.shape
    r = np.empty_like(y)
    for i in range(d):
        lo, hi = max(0, i - 2), min(d, i + 3)
        r[:, i] = y[:, i] - (y[:, lo:hi].sum(1) - y[:, i]) / ((hi - lo) - 1)
    d2 = y[:, 2:] - 2 * y[:, 1:-1] + y[:, :-2]
    sd_r = r.std(1)
    return np.stack([
        np.abs(r).max(1),
        np.abs(r).mean(1),
        sd_r,
        (np.abs(r) > 4 * sd_r[:, None] + 0.25).sum(1).astype(np.float64),
        np.abs(y[:, d // 2:].mean(1) - y[:, :d // 2].mean(1)),
        d2.std(1),
        np.abs(d2).max(1),
        np.abs(d2).mean(1),
    ], axis=1)


def main():
    json.load(open(sys.argv[1]))  # card read for contract compliance
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    nf = F.shape[1]
    mu, sd = F.mean(0), F.std(0)
    sd[sd < 1e-12] = 1.0
    Z = (F - mu) / sd
    w = np.where(y > 0.5, WP, 1.0) / len(y)
    W = np.zeros(nf); b = 0.0
    mw = np.zeros(nf); vw = np.zeros(nf); mb = vb = 0.0
    for t in range(1, EPOCHS + 1):
        s = Z @ W + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (w * (p - y))          # weighted mean gradient
        gw = Z.T @ g + L2 * W
        gb = g.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<2i", MAGIC, nf)
    out += np.concatenate([mu, sd, W, [b]]).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-handres inference: ./infer weights.bin in.rec N
 * Recomputes the 8 residual features in C (double precision, mirroring train.py), standardizes
 * with stored mu/sd and scores with stored logistic weights. Output record: one byte, the class.
 * Weights file: int32 magic 0x46525331, int32 nf; float32 mu[nf], sd[nf], W[nf], b[1]. */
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

#define NF 8

static void features(const unsigned char *xi, int d, double *f) {
    double y[512], r[512];
    if (d > 512) { fprintf(stderr, "record too long\n"); exit(3); }
    for (int i = 0; i < d; i++) y[i] = (double)xi[i] * 8.0 / 255.0 - 4.0;
    for (int i = 0; i < d; i++) {
        int lo = i - 2 < 0 ? 0 : i - 2, hi = i + 3 > d ? d : i + 3;
        double s = 0;
        for (int j = lo; j < hi; j++) s += y[j];
        r[i] = y[i] - (s - y[i]) / ((hi - lo) - 1);
    }
    double a1 = 0, a2 = 0, m1 = 0, m2 = 0;
    for (int i = 0; i < d; i++) { a1 += fabs(r[i]); m1 += r[i]; }
    a1 /= d; m1 /= d;
    double vr = 0;
    for (int i = 0; i < d; i++) vr += (r[i] - m1) * (r[i] - m1);
    double sd_r = sqrt(vr / d);
    double mx = 0; int cnt = 0;
    for (int i = 0; i < d; i++) {
        if (fabs(r[i]) > mx) mx = fabs(r[i]);
        if (fabs(r[i]) > 4 * sd_r + 0.25) cnt++;
    }
    int h = d / 2;
    double sy1 = 0, sy2 = 0;
    for (int i = 0; i < h; i++) sy1 += y[i];
    for (int i = h; i < d; i++) sy2 += y[i];
    /* second differences: d-2 values */
    double s2 = 0, s2a = 0, s2sq = 0, mx2 = 0, m2v = 0;
    int nd2 = d - 2;
    for (int i = 1; i + 1 < d; i++) {
        double v = y[i + 1] - 2 * y[i] + y[i - 1];
        s2 += v; s2a += fabs(v); s2sq += v * v;
        if (fabs(v) > mx2) mx2 = fabs(v);
    }
    m2v = s2 / nd2;
    double sd2 = sqrt((s2sq - nd2 * m2v * m2v) / nd2);
    f[0] = mx; f[1] = a1; f[2] = sd_r; f[3] = (double)cnt;
    f[4] = fabs(sy2 / (d - h) - sy1 / h);
    f[5] = sd2; f[6] = mx2; f[7] = s2a / nd2;
    (void)a2;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != 0x46525331 || nf != NF || nw != 8 + 4L * (3 * NF + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    float mu[NF], sd[NF], W[NF], b;
    memcpy(mu, wb + 8, sizeof mu); memcpy(sd, wb + 8 + sizeof mu, sizeof sd);
    memcpy(W, wb + 8 + 2 * sizeof mu, sizeof W); memcpy(&b, wb + 8 + 3 * sizeof mu, sizeof b);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double f[NF], s = (double)b;
        features(xi, (int)k, f);
        for (int j = 0; j < NF; j++) s += (double)W[j] * ((f[j] - (double)mu[j]) / (double)sd[j]);
        unsigned char cls = s > 0.0 ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&cls, 1, 1, stdout);
    }
    return 0;
}
```