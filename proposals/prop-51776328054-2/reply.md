```hypothesis
Family: label-resid (robust-residual feature linear model). Anomaly windows here are sinusoids with an injected
spike, level shift, or frequency change; a linear model on raw z-scored bytes (label-linear) must learn to be
smooth in time, which costs capacity. Instead I handcraft three residual views of each window: (1) the raw
dequantized samples, (2) deviation from a 5-sample moving-average baseline (exposes spikes and level shifts),
and (3) second differences (exposes frequency changes). A standardized multinomial logistic head on these ~191
deterministic features should beat or match label-linear at far lower cost: inference is one dot product per
class with no hidden layer, and training is closed-deterministic full-batch Adam (no RNG, so byte-identical
weights on retraining). Failure signature: dev accuracy at or below label-linear's, or residual features no
better than raw bytes alone (would show the injected anomalies are not captured by local smoothness residuals).
```

```python
"""label-resid: multinomial logistic regression on robust-residual features for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG, single thread)
Features per window of d0 bytes: raw dequantized samples (b/255*8-4), deviation from a 5-sample clipped-window
moving average, and second differences (d0-2). Standardized by train mean/sd, then softmax trained with
deterministic full-batch Adam + L2. Weights format: int32 magic 0x52455331, d, C; float32 mean[d], inv_sd[d],
W[d*C] (row-major, class inner), b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x52455331
ITERS, LR, L2 = 600, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n, d0 = x.shape
    base = np.empty_like(x)
    for j in range(d0):
        lo, hi = max(0, j - 2), min(d0, j + 3)
        base[:, j] = x[:, lo:hi].mean(axis=1)
    f1 = x
    f2 = x - base
    f3 = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]
    return np.concatenate([f1, f2, f3], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    n, d = F.shape
    mean = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-6] = 1.0
    Z = (F - mean) / sd
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((d, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, ITERS + 1):
        S = Z @ W + b
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(axis=0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, d, C)
    out += mean.astype("<f4").tobytes()
    out += (1.0 / sd).astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: logistic head on residual features. ./infer weights.bin in.rec N
 * Features per d0-byte record (must match train.py exactly):
 *   f1[j] = x[j]                        (raw, dequantized b/255*8-4), j=0..d0-1
 *   f2[j] = x[j] - movavg5_clipped[j],  j=0..d0-1
 *   f3[j] = x[j+1] - 2x[j] + x[j-1],    j=1..d0-2
 * Standardized by stored mean/inv_sd, scored by W[d][C]+b[C]; argmax, first max wins.
 * Weights: int32 magic 0x52455331, d, C; float32 mean[d], inv_sd[d], W[d*C], b[C]. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x31 || wb[1] != 0x53 || wb[2] != 0x45 || wb[3] != 0x52) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t d = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t C = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    if (d < 3 || C < 1 || C > 256 || nw != 12L + 4L * (2L * d + (long)d * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mean = (const float *)(wb + 12);
    const float *invsd = mean + d;
    const float *W = invsd + d;
    const float *b = W + (long)d * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double xf[64], f[200], s[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k < 3 || (int)k > 64) { fprintf(stderr, "item %ld bad length %u\n", i, k); return 3; }
        int d0 = (int)k;
        for (int j = 0; j < d0; j++) xf[j] = xi[j] / 255.0 * 8.0 - 4.0;
        int p = 0;
        for (int j = 0; j < d0; j++) {
            int lo = j - 2 >= 0 ? j - 2 : 0, hi = j + 3 <= d0 ? j + 3 : d0;
            double sum = 0.0;
            for (int q = lo; q < hi; q++) sum += xf[q];
            f[p++] = xf[j];
            f[p++] = xf[j] - sum / (hi - lo);
        }
        for (int j = 1; j + 1 < d0; j++) f[p++] = xf[j + 1] - 2.0 * xf[j] + xf[j - 1];
        if (p != (int)d) { fprintf(stderr, "feature mismatch\n"); return 3; }
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int j = 0; j < d; j++) {
            double z = (f[j] - mean[j]) * invsd[j];
            for (int c = 0; c < C; c++) s[c] += z * W[(long)j * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```