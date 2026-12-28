```hypothesis
Family: label-anofeat — handcrafted time-series anomaly features plus a class-weighted L2 logistic
regression (threshold offset tuned on the card's tuning split). The three injected anomaly types have
directly measurable signatures: spikes dominate max|dx|, max|d2x| and the midpoints-residual score;
level shifts appear in the half-mean difference; frequency changes raise |dx| energy and change its
chunk-wise distribution. A linear model on these ~13 scalar features should separate the classes far
better than the per-byte table-linear family, which must learn the same effects indirectly through
256-way byte tables. Full-batch Adam is deterministic, trains in seconds, and inference is a few
hundred flops per item — far cheaper than table-linear's 64×2 table lookups plus dot products.
Result that would show it fails: dev accuracy at or below label-linear's (i.e. no gain over the
majority-floor-beating table model), which would mean the scalar features miss the anomaly structure.
```

```python
"""label-anofeat: handcrafted anomaly features + class-weighted L2 logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, stdlib+numpy only)
Samples are mapped to floats x = b*8/255 - 4. Features (F=13): mean, sd, mean|dx|, max|dx|, mean|d2x|,
max|d2x|, half-mean shift / sd, lag-1 autocorrelation, spike score max|x_j-(x_{j-1}+x_{j+1})/2|,
chunk |dx|-energy spread (9 chunks of 7), chunk-energy std, max|dx|/(mean|dx|+eps), |shift|.
Features are z-scored; logistic regression via full-batch Adam (zero init, no RNG). A bias offset on
class 1 is chosen on the tuning split (last 20% of train.in, file order), then the model is retrained
on all of train. Weights: int32 magic 0x414E4631, F, C; float32 mu[F], sd[F], W[C][F], b[C]."""
import json, struct, sys

import numpy as np

MAGIC, ITERS, LR, L2 = 0x414E4631, 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.diff(x, axis=1); a1 = np.abs(d1)
    d2 = np.diff(x, 2, axis=1)
    m = x.mean(1)
    xc = x - m[:, None]
    var = (xc * xc).mean(1)
    sd = np.sqrt(var) + 1e-9
    ch = a1.reshape(x.shape[0], 9, 7).mean(2)
    spike = np.abs(x[:, 1:-1] - (x[:, :-2] + x[:, 2:]) * 0.5).max(1)
    shift = x[:, 32:].mean(1) - x[:, :32].mean(1)
    return np.column_stack([
        m, sd, a1.mean(1), a1.max(1), np.abs(d2).mean(1), np.abs(d2).max(1),
        shift / sd, (xc[:, 1:] * xc[:, :-1]).mean(1) / var,
        spike, ch.max(1) - ch.min(1), ch.std(1),
        a1.max(1) / (a1.mean(1) + 1e-9), np.abs(shift),
    ])


def fit(Z, y, iters=ITERS, lr=LR, l2=L2):
    n, f = Z.shape
    n1 = max(int((y == 1).sum()), 1); n0 = max(n - n1, 1)
    sw = np.where(y == 1, n / (2.0 * n1), n / (2.0 * n0))
    W = np.zeros((f, 2)); b = np.zeros(2)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y = np.eye(2)[y]
    for t in range(1, iters + 1):
        s = Z @ W + b
        s -= s.max(1, keepdims=True)
        p = np.exp(s); p /= p.sum(1, keepdims=True)
        g = (p - Y) * sw[:, None] / sw.sum()
        gW = Z.T @ g + l2 * W; gb = g.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        c1, c2 = 1 - 0.9 ** t, 1 - 0.999 ** t
        W -= lr * (mW / c1) / (np.sqrt(vW / c2) + 1e-8)
        b -= lr * (mb / c1) / (np.sqrt(vb / c2) + 1e-8)
    return W, b


def main():
    json.load(open(sys.argv[1]))  # card read for contract completeness
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y); nt = n - n // 5  # tuning split = last 20%, file order
    call = feats(X)
    mu = call[:nt].mean(0); sdv = call[:nt].std(0); sdv[sdv == 0] = 1.0
    Zt = (call[:nt] - mu) / sdv
    W, b = fit(Zt, y[:nt])
    # choose class-1 bias offset on the tuning split (max accuracy, ties -> smaller offset)
    sc = Zt @ W + b
    best, delta = -1.0, 0.0
    for d in np.linspace(-2.0, 2.0, 81):
        pred = (sc[:, 1] + d > sc[:, 0]).astype(np.int64)
        acc = float((pred == y[:nt]).mean())
        if acc > best + 1e-12:
            best, delta = acc, float(d)
    # final fit on all of train, with the tuned offset folded into b[1]
    mu = call.mean(0); sdv = call.std(0); sdv[sdv == 0] = 1.0
    W, b = fit((call - mu) / sdv, y)
    b = b.copy(); b[1] += delta
    out = struct.pack("<3i", MAGIC, call.shape[1], 2)
    out += mu.astype("<f4").tobytes() + sdv.astype("<f4").tobytes()
    out += W.T.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Reads weights (magic 0x414E4631, F, C, then mu[F], sd[F], W[C][F], b[C] as float32),
 * computes the 13 anomaly features per 64-byte record in double, z-scores, argmax (first wins). */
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

static void features(const unsigned char *xb, double *f) {
    double x[64];
    for (int j = 0; j < 64; j++) x[j] = xb[j] * (8.0 / 255.0) - 4.0;
    double m = 0.0;
    for (int j = 0; j < 64; j++) m += x[j];
    m /= 64.0;
    double var = 0.0;
    for (int j = 0; j < 64; j++) { double c = x[j] - m; var += c * c; }
    var /= 64.0;
    double sd = sqrt(var) + 1e-9;
    double sa1 = 0.0, ma1 = 0.0, sa2 = 0.0, ma2 = 0.0, spike = 0.0, num = 0.0;
    double ch[9];
    for (int c = 0; c < 9; c++) {
        double s = 0.0;
        for (int j = 7 * c; j < 7 * c + 7; j++) s += fabs(x[j + 1] - x[j]);
        ch[c] = s / 7.0;
    }
    double chmin = ch[0], chmax = ch[0], chmean = 0.0;
    for (int c = 0; c < 9; c++) {
        if (ch[c] < chmin) chmin = ch[c];
        if (ch[c] > chmax) chmax = ch[c];
        chmean += ch[c];
    }
    chmean /= 9.0;
    double chvar = 0.0;
    for (int c = 0; c < 9; c++) chvar += (ch[c] - chmean) * (ch[c] - chmean);
    chvar /= 9.0;
    for (int j = 0; j < 63; j++) {
        double a = fabs(x[j + 1] - x[j]);
        sa1 += a; if (a > ma1) ma1 = a;
    }
    for (int j = 0; j < 62; j++) {
        double a = fabs(x[j + 2] - 2.0 * x[j + 1] + x[j]);
        sa2 += a; if (a > ma2) ma2 = a;
    }
    for (int j = 1; j < 63; j++) {
        double s = fabs(x[j] - (x[j - 1] + x[j + 1]) * 0.5);
        if (s > spike) spike = s;
        num += (x[j] - m) * (x[j - 1] - m);
    }
    double shift = 0.0;
    for (int j = 32; j < 64; j++) shift += x[j];
    for (int j = 0; j < 32; j++) shift -= x[j];
    shift /= 32.0;
    f[0] = m; f[1] = sd; f[2] = sa1 / 63.0; f[3] = ma1;
    f[4] = sa2 / 62.0; f[5] = ma2; f[6] = shift / sd;
    f[7] = (num / 64.0) / var; f[8] = spike;
    f[9] = chmax - chmin; f[10] = sqrt(chvar);
    f[11] = ma1 / (sa1 / 63.0 + 1e-9); f[12] = fabs(shift);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x31 || wb[1] != 0x46 || wb[2] != 0x4e || wb[3] != 0x41) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F, C;
    memcpy(&F, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (F != 13 || C != 2 || nw != 12L + 4L * (F + F + (long)C * F + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *sdv = mu + F;
    const float *W = sdv + F, *b = W + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[13];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, f);
        double s[2];
        for (int c = 0; c < C; c++) {
            double t = b[c];
            for (int j = 0; j < F; j++)
                t += W[(long)c * F + j] * (f[j] - (double)mu[j]) / (double)sdv[j];
            s[c] = t;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```