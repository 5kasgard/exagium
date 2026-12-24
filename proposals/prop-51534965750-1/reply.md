```hypothesis
Family: label-resfeat — a signal-processing feature family, not a raw-byte family. train.py estimates per-position mean/sd
from the training windows, dequantizes each byte back to signal level, and forms 64 residual z-scores plus 10 window-level
features: max/mean |z| (spike), mean z and first-half vs second-half mean (level shift), mean/max |second difference|,
mean |first difference|, and half-window sign-change counts (frequency change). A single logistic layer trained with Adam
(seed 1, deterministic) maps these to {anomalous, normal}; the decision threshold is tuned on the card's tuning split
(last 20% of train.in, file order) and folded into the bias. Why it should win: the three injected anomaly types each
have a direct linear signature in residual space, while label-linear must learn position-wise byte tables from ~4k
examples; the 10% rate and byte quantization are handled exactly. Failure mode: if residual features saturate (e.g.
spikes clip to the byte range) or the generator's anomalies don't match these statistics, dev accuracy will not beat
label-linear's; then this family should be dropped.
```

```python
"""label-resfeat: per-position residual z-scores + window statistics -> logistic layer.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Weights format: int32 magic 0x52465331, d, F, C(=2); float32 mu[d], sd[d], W[F], b (threshold folded in).
Score s = W.feat + b; predict 1 iff s > 0."""
import json, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 0.05, 1e-4, 64, 400
MAGIC = 0x52465331


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sig(X):
    return X.astype(np.float32) * (8.0 / 255.0) - 4.0


def feats(X, mu, sd):
    z = (sig(X) - mu) / sd
    d1 = np.diff(z, axis=1)
    d2 = np.diff(z, 2, axis=1)
    s = np.sign(z)
    ch = s[:, :-1] * s[:, 1:] < 0
    ex = [np.abs(z).max(1, keepdims=True), np.abs(z).mean(1, keepdims=True), z.mean(1, keepdims=True),
          z[:, 32:].mean(1, keepdims=True) - z[:, :32].mean(1, keepdims=True),
          np.abs(d2).mean(1, keepdims=True), np.abs(d2).max(1, keepdims=True),
          np.abs(d1).mean(1, keepdims=True),
          ch[:, :32].sum(1, keepdims=True).astype(np.float32), ch[:, 32:].sum(1, keepdims=True).astype(np.float32)]
    return np.concatenate([z] + ex, axis=1).astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X)
    x = sig(X)
    mu = x[y == 0].mean(0).astype(np.float32)
    sd = x[y == 0].std(0).astype(np.float32)
    sd = np.maximum(sd, 1e-6)
    Z = feats(X, mu, sd)
    nF = Z.shape[1]
    rng = np.random.default_rng(SEED)
    w = np.zeros(nF, np.float32)
    b = 0.0
    mw = np.zeros(nF, np.float32); vw = np.zeros(nF, np.float32)
    mb = vb = 0.0
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s0 in range(0, n, BATCH):
            idx = order[s0:s0 + BATCH]
            zb, yb = Z[idx], y[idx].astype(np.float32)
            p = 1.0 / (1.0 + np.exp(-(zb @ w + b)))
            g = (p - yb)
            gw = (zb.T @ g) / len(yb) + L2 * w
            gb = np.float32(g.mean())
            t += 1
            mw *= 0.9; mw += 0.1 * gw; vw *= 0.999; vw += 0.001 * gw * gw
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            w -= np.float32(LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8))
            b -= np.float32(LR * (mb / (1 - 0.9 ** t)) / (math_sqrt(vb / (1 - 0.999 ** t)) + 1e-8))
    # tune the decision threshold on the tuning split (last 20% of train.in, file order)
    ntr = n - n // 5
    Zt, yt = Z[ntr:], y[ntr:]
    sc = Zt @ w + b
    order = np.argsort(sc)
    ss, ys = sc[order], yt[order]
    best_t, best_acc = 0.0, -1.0
    tot = len(yt)
    pos_above = int(ys.sum())
    for i in range(tot + 1):
        # predict 1 iff sc > t; with t = ss[i-1] boundary: items above index i-1 predicted 1
        acc = ((tot - i) - (pos_above - (ys[:i].sum() if i else 0)) * 0)  # placeholder, computed below
    # explicit: accuracy for threshold between sorted scores i-1 and i
    neg_below = np.cumsum(1 - ys)          # correctly-predicted 0s below cut i
    pos_above_c = np.cumsum(ys[::-1])[::-1]  # correctly-predicted 1s at/above cut i
    for i in range(tot + 1):
        acc = (neg_below[i] + pos_above_c[i]) / tot
        if acc > best_acc:
            best_acc = acc
            best_t = float(ss[i]) if i < tot else float(ss[-1] + 1.0)
    b = np.float32(b - best_t)
    out = struct.pack("<4i", MAGIC, d, nF, 2)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


def math_sqrt(v):
    return float(v) ** 0.5


if __name__ == "__main__":
    main()
```

```c
/* label-resfeat inference: ./infer weights.bin in.rec N
 * Record = d bytes; output = one byte, class (1 iff score > 0). Format: see train.py. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (int32_t)wb[3] << 24;
    int32_t d = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t F = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    int32_t C = wb[12] | wb[13] << 8 | wb[14] << 16 | (int32_t)wb[15] << 24;
    if (magic != 0x52465331 || C != 2 || d < 3 || F != d + 9 ||
        nw != 16L + 4L * (2L * d + F + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 16), *sd = mu + d, *W = sd + d;
    float bias; memcpy(&bias, W + F, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[512], feat[512];
    if (d > 512) { fprintf(stderr, "d too large\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            float v = (float)xi[j] * (8.0f / 255.0f) - 4.0f;
            z[j] = (v - mu[j]) / sd[j];
            feat[j] = z[j];
        }
        float maxaz = 0.0f, sumaz = 0.0f, sumz = 0.0f, sum1 = 0.0f, sum2 = 0.0f;
        for (int j = 0; j < d; j++) {
            float az = z[j] > 0 ? z[j] : -z[j];
            if (az > maxaz) maxaz = az;
            sumaz += az; sumz += z[j];
            if (j < d / 2) sum1 += z[j]; else sum2 += z[j];
        }
        float sd1 = 0.0f, sd2max = 0.0f, sf = 0.0f;
        for (int j = 0; j + 2 < d; j++) {
            float v = z[j + 2] - 2.0f * z[j + 1] + z[j];
            float a = v > 0 ? v : -v;
            sd1 += a; if (a > sd2max) sd2max = a;
        }
        int n2 = d - 2;
        for (int j = 0; j + 1 < d; j++) {
            float v = z[j + 1] - z[j];
            sf += v > 0 ? v : -v;
        }
        int nd1 = d - 1;
        float zmean = sumz / d;
        int zc1 = 0, zc2 = 0;
        for (int j = 0; j + 1 < d; j++) {
            int s1 = (z[j] > zmean) - (z[j] < zmean);
            int s2 = (z[j + 1] > zmean) - (z[j + 1] < zmean);
            if (s1 * s2 < 0) { if (j < d / 2) zc1++; else zc2++; }
        }
        feat[d + 0] = maxaz;
        feat[d + 1] = sumaz / d;
        feat[d + 2] = zmean;
        feat[d + 3] = sum2 / (d - d / 2) - sum1 / (d / 2);
        feat[d + 4] = sd1 / n2;
        feat[d + 5] = sd2max;
        feat[d + 6] = sf / nd1;
        feat[d + 7] = (float)zc1;
        feat[d + 8] = (float)zc2;
        float s = bias;
        for (int f = 0; f < F; f++) s += W[f] * feat[f];
        unsigned char out = s > 0.0f ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```