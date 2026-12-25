```hypothesis
Family: label-featwin — temporal-feature windows. Instead of learning from raw bytes, extract 12
hand-built per-window statistics aimed at the three anomaly types in the card: spike (max deviation
from a 9-sample local mean), level shift (max pairwise difference of 16-sample block means), and
frequency change (second-half vs first-half second-difference energy ratio), plus generic stats
(mean, std, diff moments, lag-1 autocorrelation, range, outlier count). A logistic layer on the
z-scored features is trained full-batch with Adam (deterministic, no RNG, seconds of runtime).
Raw-byte linear models must approximate temporal operators with per-byte lookup tables, which is
hard for shift/segment features; these features expose them directly, so dev accuracy should exceed
label-linear while inference is ~a few hundred flops per item (cheaper than a 64x256 table walk).
Falsification: if dev accuracy is <= label-linear's, the engineered features are not capturing the
anomaly generator and the family should be dropped.
```

```python
"""Feature-window family for fixed-size ordinal label tasks (anomaly windows).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, single thread, no RNG)
Per window of d bytes (decoded x = b/255*8 - 4), 12 temporal features: mean, std, max/mean |d1|,
max/mean |d2|, max deviation from a 9-sample centered local mean (spike), max pairwise block-mean
difference over four 16-sample blocks (level shift), second- vs first-half second-difference energy
ratio (frequency change), lag-1 autocorrelation, range, count(|d1| > 3 sd). Z-scored with training
statistics, then a logistic (softmax) layer trained full-batch with Adam, L2 1e-3, 500 epochs.
Weights format: int32 magic 0x31464131, k (features), C (classes), 0; float32 mu[k], sd[k],
W[k][C] (row-major), b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x31464131
EPOCHS, LR, L2 = 500, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(w):
    n = w.shape[0]
    m = w.mean(1, keepdims=True)
    sd = np.maximum(w.std(1, keepdims=True), 1e-9)
    d1 = np.diff(w, axis=1)
    d2 = np.diff(w, n=2, axis=1)
    cs = np.zeros((n, w.shape[1] + 1))
    cs[:, 1:] = w.cumsum(1)
    idx = np.arange(w.shape[1])
    lo = np.clip(idx - 4, 0, w.shape[1] - 1)
    hi = np.clip(idx + 5, 0, w.shape[1])
    lm = (cs[:, hi] - cs[:, lo]) / (hi - lo)
    bm = w.reshape(n, 4, -1).mean(2)
    bmd = np.abs(bm[:, None, :] - bm[:, :, None]).reshape(n, -1).max(1)
    s2 = (d2[:, d2.shape[1] // 2:] ** 2).sum(1)
    s1 = (d2[:, :d2.shape[1] // 2] ** 2).sum(1)
    num = ((w[:, :-1] - m) * (w[:, 1:] - m)).sum(1)
    return np.column_stack([
        m[:, 0], sd[:, 0],
        np.abs(d1).max(1), np.abs(d1).mean(1),
        np.abs(d2).max(1), np.abs(d2).mean(1),
        np.abs(w - lm).max(1), bmd,
        (s2 - s1) / (sd[:, 0] ** 2),
        num / (w.shape[1] - 1.0) / (sd[:, 0] ** 2),
        w.max(1) - w.min(1),
        (np.abs(d1) > 3 * sd).sum(1).astype(np.float64),
    ])


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    w = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    F = features(w)
    mu = F.mean(0)
    sdv = F.std(0)
    sdv[sdv < 1e-12] = 1.0
    Z = (F - mu) / sdv
    n, k = Z.shape
    W = np.zeros((k, C))
    b = np.zeros(C)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    for t in range(1, EPOCHS + 1):
        S = Z @ W + b
        S -= S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW
        vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, k, C, 0)
    out += mu.astype("<f4").tobytes() + sdv.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Feature-window family: ./infer weights.bin in.rec N
 * Reads N records of d bytes each, computes the same 12 temporal features as train.py (double
 * precision), z-scores them with stored mu/sd, applies a linear layer, and writes the argmax class
 * byte per record. Weights format: see train.py. N = 0 validates weights and exits. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x31464131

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || (wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24) != MAGIC) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t k = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t C = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    if (k != 12 || C != 2 || nw != 16 + 4L * (2L * k + (long)k * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sd = mu + k;
    const float *W = sd + k, *B = W + (long)k * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double w[64], d1[63], d2[62], cs[65], bm[4], F[12], z[12];
    for (long i = 0; i < N; i++) {
        uint32_t rl; const unsigned char *xi = next_rec(x, nx, &pos, &rl);
        if ((int)rl != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, rl); return 3; }
        double m = 0.0;
        for (int j = 0; j < 64; j++) { w[j] = xi[j] / 255.0 * 8.0 - 4.0; m += w[j]; }
        m /= 64.0;
        double var = 0.0, mn = w[0], mx = w[0];
        for (int j = 0; j < 64; j++) {
            var += (w[j] - m) * (w[j] - m);
            if (w[j] < mn) mn = w[j];
            if (w[j] > mx) mx = w[j];
        }
        var /= 64.0;
        double s = sqrt(var); if (s < 1e-9) s = 1e-9;
        double a1 = 0.0, a2 = 0.0, e1 = 0.0, e2 = 0.0, cnt = 0.0;
        for (int j = 0; j < 63; j++) {
            d1[j] = w[j + 1] - w[j];
            double ad = fabs(d1[j]);
            if (ad > a1) a1 = ad;
            e1 += ad;
            if (ad > 3.0 * s) cnt += 1.0;
        }
        for (int j = 0; j < 62; j++) {
            d2[j] = w[j + 2] - 2.0 * w[j + 1] + w[j];
            double ad = fabs(d2[j]);
            if (ad > a2) a2 = ad;
            e2 += ad;
        }
        cs[0] = 0.0;
        for (int j = 0; j < 64; j++) cs[j + 1] = cs[j] + w[j];
        double sp = 0.0;
        for (int j = 0; j < 64; j++) {
            int lo = j - 4; if (lo < 0) lo = 0;
            int hi = j + 5; if (hi > 64) hi = 64;
            double lm = (cs[hi] - cs[lo]) / (double)(hi - lo);
            double ad = fabs(w[j] - lm);
            if (ad > sp) sp = ad;
        }
        for (int bl = 0; bl < 4; bl++) {
            double t = 0.0;
            for (int j = 0; j < 16; j++) t += w[bl * 16 + j];
            bm[bl] = t / 16.0;
        }
        double bd = 0.0;
        for (int a = 0; a < 4; a++)
            for (int b2 = a + 1; b2 < 4; b2++) {
                double ad = fabs(bm[a] - bm[b2]);
                if (ad > bd) bd = ad;
            }
        double s2 = 0.0, s1 = 0.0, num = 0.0;
        for (int j = 31; j < 62; j++) s2 += d2[j] * d2[j];
        for (int j = 0; j < 31; j++) s1 += d2[j] * d2[j];
        for (int j = 0; j < 63; j++) num += (w[j] - m) * (w[j + 1] - m);
        F[0] = m; F[1] = s;
        F[2] = a1; F[3] = e1 / 63.0;
        F[4] = a2; F[5] = e2 / 62.0;
        F[6] = sp; F[7] = bd;
        F[8] = (s2 - s1) / (s * s);
        F[9] = num / 63.0 / (s * s);
        F[10] = mx - mn; F[11] = cnt;
        for (int j = 0; j < k; j++) {
            double sdv = sd[j] == 0.0f ? 1.0 : (double)sd[j];
            z[j] = (F[j] - (double)mu[j]) / sdv;
        }
        double s0 = (double)B[0], s1c = (double)B[1];
        for (int j = 0; j < k; j++) {
            s0 += (double)W[(long)j * C + 0] * z[j];
            s1c += (double)W[(long)j * C + 1] * z[j];
        }
        unsigned char out = s1c > s0 ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```