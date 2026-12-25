```hypothesis
Family: "label-anofeat" — a hand-crafted anomaly-feature + multinomial logistic family, distinct from all existing
table/n-gram/knn/gbdt families. The 64 samples are dequantized to floats, and 15 features are computed: robust
residuals from a moving median (spike/shift evidence: max|residual|, residual std, tail fraction), second-difference
energy (spikes), per-block (4x16) std / first-difference energy / zero-crossing spread (frequency change), and
half-window residual-mean shifts (level shift). A standardized logistic model is trained on these.
Why: the anomalies are generative outliers (spike, +6sd shift, frequency change), so detectors aimed exactly at
those signatures should linearly separate them far better than a per-byte linear table, which must learn the
smooth-sinusoid shape from raw bytes. Frequency-change windows are nearly invisible to per-byte lookup but show a
large block-wise derivative/zero-crossing spread.
Falsification: if dev accuracy of this family does not exceed label-linear (and cost per item is then pointless),
or if the robust features are no better than raw std, the generative-signature hypothesis is wrong for this data.
```

```python
"""label-anofeat: hand-crafted anomaly features + multinomial logistic for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG use, single thread)
Features (on y = x/31.875 - 4, i.e. (x+4)/8):
  0 max|second difference|, 1 mean|second difference|,
  2 max|residual vs moving-median(7, edge-padded)|, 3 residual std, 4 fraction |residual|>3,
  5 max over 16-sample blocks of |mean(resid 2nd half) - mean(resid 1st half)|, 6 |mean(resid left) - mean(resid right)|,
  7 block-std max-min, 8 block-std std, 9 block mean|d1| max-mean, 10 block mean|d1| std,
  11 block zero-crossings max-min, 12 block zero-crossings std, 13 y std, 14 y max-min.
Weights file: int32 magic 0x41455431, F, C, 0; then float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

EPOCHS, LR, L2 = 3000, 0.05, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    Y = X.astype(np.float64) / 31.875 - 4.0
    n, d = Y.shape
    pad = np.pad(Y, ((0, 0), (3, 3)), mode="edge")
    R = Y - np.median(sliding_window_view(pad, 7), axis=2)
    sd2 = np.abs(Y[:, 2:] - 2.0 * Y[:, 1:-1] + Y[:, :-2])
    Bs = Y.reshape(n, 4, d // 4)
    Rb = R.reshape(n, 4, d // 4)
    bstd = Bs.std(axis=2)
    bd1 = np.abs(np.diff(Bs, axis=2)).mean(axis=2)
    zc = ((Bs[:, :, 1:] * Bs[:, :, :-1]) < 0).sum(axis=2).astype(np.float64)
    rshift = np.abs(Rb[:, :, d // 8:].mean(axis=(1, 2)) - Rb[:, :, :d // 8].mean(axis=(1, 2)))
    return np.column_stack([
        sd2.max(1), sd2.mean(1),
        np.abs(R).max(1), R.std(1), (np.abs(R) > 3.0).mean(1),
        rshift, np.abs(R[:, :d // 2].mean(1) - R[:, d // 2:].mean(1)),
        bstd.max(1) - bstd.min(1), bstd.std(1),
        bd1.max(1) - bd1.mean(1), bd1.std(1),
        zc.max(1) - zc.min(1), zc.std(1),
        Y.std(1), Y.max(1) - Y.min(1),
    ])


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    n, f = Z.shape
    W = np.zeros((f, C))
    b = np.zeros(C)
    Y1 = np.eye(C)[y]
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    for t in range(1, EPOCHS + 1):
        s = Z @ W + b
        s -= s.max(1, keepdims=True)
        P = np.exp(s)
        P /= P.sum(1, keepdims=True)
        G = (P - Y1) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW
        vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x41455431, f, C, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes the 15 anomaly features per 64-byte record and scores with a stored linear model.
 * Weights file (see train.py): int32 magic 0x41455431, F, C, 0; float32 mu[F], sd[F], W[F][C], b[C].
 * Output: one byte per record, the argmax class (first max wins). */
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

static int cmpf(const void *a, const void *b) {
    float x = *(const float *)a, y = *(const float *)b;
    return (x > y) - (x < y);
}

/* moving median of 7 with edge padding (index clamping) */
static float med7(const float *y, int d, int i) {
    float w[7];
    for (int t = 0; t < 7; t++) {
        int j = i + t - 3;
        if (j < 0) j = 0;
        if (j > d - 1) j = d - 1;
        w[t] = y[j];
    }
    qsort(w, 7, sizeof(float), cmpf);
    return w[3];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x41455431) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F < 1 || F > 4096 || C < 1 || C > 256 || nw != 16 + 4L * ((long)F * 2 + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *iv = mu + F;
    const float *W = iv + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float y[64], r[64], *z = malloc(sizeof(float) * F), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        int d = 64;
        for (int j = 0; j < d; j++) y[j] = xi[j] / 31.875f - 4.0f;
        for (int j = 0; j < d; j++) r[j] = y[j] - med7(y, d, j);
        /* features, in the same order as train.py */
        double f0 = 0, f1 = 0, f2 = 0, sr = 0, cnt = 0;
        for (int j = 2; j < d; j++) {
            double a = fabs(y[j] - 2.0 * y[j - 1] + y[j - 2]);
            if (a > f0) f0 = a;
            f1 += a;
        }
        f1 /= (d - 2);
        for (int j = 0; j < d; j++) {
            double a = fabs(r[j]);
            if (a > f2) f2 = a;
            sr += r[j] * r[j];
            if (a > 3.0) cnt += 1.0;
        }
        double f3 = sqrt(sr / d), f4 = cnt / d;
        double bstd[4], bd1[4], zc[4], f5 = 0;
        for (int bl = 0; bl < 4; bl++) {
            const float *yb = y + bl * 16, *rb = r + bl * 16;
            double m1 = 0, m2 = 0, e = 0, sd = 0, mv = 0, z = 0;
            for (int j = 0; j < 16; j++) {
                if (j < 8) m1 += rb[j]; else m2 += rb[j];
                if (j) e += fabs(yb[j] - yb[j - 1]);
                mv += yb[j];
            }
            m1 /= 8; m2 /= 8; mv /= 16;
            if (fabs(m2 - m1) > f5) f5 = fabs(m2 - m1);
            bd1[bl] = e / 15;
            for (int j = 0; j < 16; j++) sd += (yb[j] - mv) * (yb[j] - mv);
            bstd[bl] = sqrt(sd / 16);
            zc[bl] = 0;
            for (int j = 1; j < 16; j++) if ((yb[j] < 0) != (yb[j - 1] < 0)) zc[bl] += 1;
        }
        double f6 = 0, f7, f8 = 0, f9 = 0, f10 = 0, f11, f12 = 0, f13 = 0, f14;
        f6 = fabs((r[0] + r[31] + 0.0) / 0); /* replaced below */
        (void)f6;
        double lr_ = 0;
        for (int j = 0; j < 32; j++) lr_ += r[j];
        for (int j = 32; j < d; j++) lr_ -= r[j];
        f6 = fabs(lr_ / 32);
        double mx = bstd[0], mn = bstd[0], m1 = bstd[0];
        for (int bl = 1; bl < 4; bl++) {
            if (bstd[bl] > mx) mx = bstd[bl];
            if (bstd[bl] < mn) mn = bstd[bl];
            m1 += bstd[bl];
        }
        m1 /= 4;
        for (int bl = 0; bl < 4; bl++) f8 += (bstd[bl] - m1) * (bstd[bl] - m1);
        f8 = sqrt(f8 / 4);
        f7 = mx - mn;
        mx = bd1[0]; m1 = bd1[0];
        for (int bl = 1; bl < 4; bl++) {
            if (bd1[bl] > mx) mx = bd1[bl];
            m1 += bd1[bl];
        }
        m1 /= 4;
        for (int bl = 0; bl < 4; bl++) f10 += (bd1[bl] - m1) * (bd1[bl] - m1);
        f10 = sqrt(f10 / 4);
        f9 = mx - m1;
        mx = zc[0]; mn = zc[0]; m1 = zc[0];
        for (int bl = 1; bl < 4; bl++) {
            if (zc[bl] > mx) mx = zc[bl];
            if (zc[bl] < mn) mn = zc[bl];
            m1 += zc[bl];
        }
        m1 /= 4;
        for (int bl = 0; bl < 4; bl++) f12 += (zc[bl] - m1) * (zc[bl] - m1);
        f12 = sqrt(f12 / 4);
        f11 = mx - mn;
        double mv = 0;
        for (int j = 0; j < d; j++) mv += y[j];
        mv /= d;
        for (int j = 0; j < d; j++) f13 += (y[j] - mv) * (y[j] - mv);
        f13 = sqrt(f13 / d);
        mx = y[0]; mn = y[0];
        for (int j = 1; j < d; j++) {
            if (y[j] > mx) mx = y[j];
            if (y[j] < mn) mn = y[j];
        }
        f14 = mx - mn;
        double fv[15] = {f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11, f12, f13, f14};
        for (int j = 0; j < F && j < 15; j++) z[j] = (float)((fv[j] - (double)mu[j]) / (double)iv[j]);
        for (int j = 15; j < F; j++) z[j] = 0.0f;
        for (int c = 0; c < C; c++) {
            double a = (double)b[c];
            for (int j = 0; j < F; j++) a += (double)z[j] * (double)W[(long)j * C + c];
            s[c] = (float)a;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```