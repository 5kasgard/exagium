```hypothesis
Family: label-featmlp — a handcrafted anomaly-feature MLP. The three injected anomaly types each leave a
cheap scalar fingerprint on a 64-sample quantized window: spikes give huge first/second differences and
large point-to-neighbour deviations, level shifts give a big half-mean gap and a large offset of a local
16-sample mean from the global mean, frequency changes change the sign-change count of the first
difference and the mean absolute difference. Training fits a tiny standardized-feature MLP (8 features,
8 hidden units) with class-balanced logistic loss on the train split only; inference is ~a few hundred
flops per item, far below label-linear's 64×W table walk. It should beat label-linear because label-linear
must learn these statistics implicitly through per-position byte tables with ~4000 noisy examples, while
the features are the right inductive bias for injected anomalies. Failure mode: if sinusoid phase/amplitude
variation makes these features overlap heavily between anomalous and normal windows (dev accuracy at or
below the 0.895 majority floor, or below label-linear), the bias is wrong and the family should be dropped.
```

```python
"""label-featmlp: handcrafted anomaly-feature MLP for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (on raw byte values): max|first diff|, second max|first diff|, mean-second-half minus mean-first-half,
max point-vs-neighbour-mean deviation, first-difference sign changes, max|second diff|, mean|first diff|,
max |16-sample mean - global mean|. Standardized, then one ReLU hidden layer (H=8) with class-balanced
softmax cross-entropy, Adam lr 3e-3, minibatch 64, 300 epochs. Weights file:
int32 magic 0x46544D31, d, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

H, SEED, LR, L2, BATCH, EPOCHS = 8, 1, 3e-3, 1e-4, 64, 300
MAGIC = 0x46544D31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(B):
    # B: float64 (n, d), d >= 16
    d1 = B[:, 1:] - B[:, :-1]
    a = np.abs(d1)
    top = np.partition(a, -2, axis=1)
    f0 = top[:, -1]
    f1 = top[:, -2]
    f2 = B[:, B.shape[1] // 2:].mean(1) - B[:, :B.shape[1] // 2].mean(1)
    mid = (B[:, :-2] + B[:, 2:]) * 0.5
    f3 = np.abs(B[:, 1:-1] - mid).max(1)
    f4 = (d1[:, 1:] * d1[:, :-1] < 0).sum(1).astype(np.float64)
    d2 = B[:, 2:] - 2.0 * B[:, 1:-1] + B[:, :-2]
    f5 = np.abs(d2).max(1)
    f6 = a.mean(1)
    cm = np.concatenate([np.zeros((B.shape[0], 1)), np.cumsum(B, axis=1)], axis=1)
    w = 16
    m16 = (cm[:, w:] - cm[:, :-w]) / w
    f7 = np.abs(m16 - B.mean(1, keepdims=True)).max(1)
    return np.stack([f0, f1, f2, f3, f4, f5, f6, f7], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(y)
    F = feats(X.astype(np.float64)).shape[1]
    mu = feats(X.astype(np.float64)).mean(0)
    sd = feats(X.astype(np.float64)).std(0)
    sd[sd == 0] = 1.0
    Z = ((feats(X.astype(np.float64)) - mu) / sd).astype(np.float32)
    # class-balanced sample weights
    cls_w = np.ones(C, np.float64)
    for c in range(C):
        cnt = (y == c).sum()
        if cnt > 0:
            cls_w[c] = n / (C * cnt)
    sw = cls_w[y].astype(np.float32)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, ww = Z[idx], y[idx], sw[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return P * ww[:, None]

            g = sg(h @ W2 + b2)
            g = (g / ww.sum()).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, d, F, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featmlp inference: ./infer weights.bin in.rec N
 * Weight format (see train.py): int32 magic 0x46544D31, d, F, H, C; float32 mu[F], sd[F],
 * W1[F][H] row-major, b1[H], W2[H][C] row-major, b2[C]. Output: one byte class per record. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXF 8
#define MAXH 64
#define MAXC 8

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

static double fabs1(double x) { return x < 0 ? -x : x; }

/* same features as train.py, on raw byte values */
static void compute_feats(const unsigned char *b, int d, double *f) {
    double mx1 = 0, mx2 = 0, sum = 0, sa = 0, sc = 0;
    int sgn = 0;
    for (int t = 0; t + 1 < d; t++) {
        double a = fabs1((double)b[t + 1] - (double)b[t]);
        sa += a;
        if (a > mx1) { mx2 = mx1; mx1 = a; } else if (a > mx2) mx2 = a;
        if (t + 2 < d) sc += ((double)b[t + 1] - b[t]) * ((double)b[t + 2] - b[t + 1]) < 0;
        sum += b[t];
    }
    sum += b[d - 1];
    double mean = sum / d;
    double f2 = 0, f3 = 0, f5 = 0, f7 = 0;
    int h = d / 2;
    for (int t = 0; t < h; t++) f2 -= b[t];
    for (int t = h; t < d; t++) f2 += b[t];
    for (int t = 1; t + 1 < d; t++) {
        double dev = fabs1(b[t] - 0.5 * ((double)b[t - 1] + b[t + 1]));
        double d2 = fabs1((double)b[t + 1] - 2.0 * b[t] + b[t - 1]);
        if (dev > f3) f3 = dev;
        if (d2 > f5) f5 = d2;
    }
    /* max |16-window mean - global mean| */
    double cs = 0;
    double run = 0;
    for (int t = 0; t < d; t++) {
        run += b[t];
        if (t >= 16) run -= b[t - 16];
        if (t >= 15) {
            double m = run / 16.0;
            double e = fabs1(m - mean);
            if (e > f7) f7 = e;
        }
        (void)cs;
    }
    f[0] = mx1; f[1] = mx2; f[2] = f2; f[3] = f3;
    f[4] = (double)sc; f[5] = f5; f[6] = sa / (d - 1); f[7] = f7;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || (wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24) != 0x46544D31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t d, F, H, C;
    memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4); memcpy(&H, wb + 12, 4); memcpy(&C, wb + 16, 4);
    if (d < 16 || F < 1 || F > MAXF || H < 1 || H > MAXH || C < 1 || C > MAXC ||
        nw != (long)16 + 4L * (F + F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char *rec = malloc(d);
    double f[MAXF];
    double hid[MAXH];
    float s[MAXC];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(rec, xi, d);
        compute_feats(rec, d, f);
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < F; j++) a += ((float)f[j] - mu[j]) / sd[j] * W1[(long)j * H + u];
            hid[u] = a > 0 ? a : 0;
        }
        for (int c = 0; c < C; c++) {
            s[c] = b2[c];
            for (int u = 0; u < H; u++) s[c] += (float)hid[u] * W2[(long)u * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```