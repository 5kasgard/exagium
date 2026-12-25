```hypothesis
Family: label-featmlp — a handcrafted anomaly-feature extractor (level shift, spikes via
first/second differences, residual from a 9-tap moving average, residual std/max, zero
crossings, lag-1 autocorrelation, half-window std ratio, mean) feeding a small ReLU MLP
(16 hidden units), trained with Adam in numpy and exported as plain float32 weights.
Why: the three injected anomaly types (spike, level shift, frequency change) are almost
linearly separable in these statistics, so a tiny model on good features should beat the
byte-table label-linear family that must learn the signal shapes from raw bytes, while
inference stays ~10x cheaper (O(d) feature computation, no 256-entry table lookups).
Falsification: if dev accuracy of the feature-MLP does not exceed label-linear's dev
accuracy (or match it at lower ns/item), the features do not capture the generators and
the family should be dropped.
```

```python
"""Feature-MLP family for the anomaly label task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1)
Handcrafted per-window statistics (level shift, spike magnitudes, moving-average residual
stats, zero crossings, lag-1 autocorrelation, half-window std ratio, mean) standardized,
then one ReLU hidden layer (H=16) + softmax, Adam lr 3e-2, L2 1e-3, batch 64, 300 epochs.
Decision threshold tuned on the last 20% of train.in (file order), then refit on all of
train. Exported: int32 magic 0x46454131, nf, H, C; float32 mu[nf], sd[nf],
W1[nf][H], b1[H], W2[H][C], b2[C] (class-1 logit carries the tuned threshold shift)."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x46454131
H = 16
SEED, LR, L2, BATCH, EPOCHS = 1, 3e-2, 1e-3, 64, 300


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    y = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d = y.shape[1]
    m1 = y[:, :d // 2].mean(1)
    m2 = y[:, d // 2:].mean(1)
    d1 = np.diff(y, axis=1)
    d2 = np.diff(y, 2, axis=1)
    k = 9
    pad = k // 2
    yp = np.pad(y, ((0, 0), (pad, pad)), mode="edge")
    c = np.cumsum(yp, axis=1)
    ma = (c[:, k:] - c[:, :-k]) / k
    r = y - ma
    r = r - r.mean(1, keepdims=True)
    zc = ((r[:, :-1] * r[:, 1:]) < 0).sum(1).astype(np.float64)
    my = y.mean(1, keepdims=True)
    a, b = y[:, :-1] - my, y[:, 1:] - my
    lag1 = (a * b).sum(1) / (np.sqrt((a * a).sum(1) * (b * b).sum(1)) + 1e-9)
    s1 = y[:, :d // 2].std(1) + 1e-3
    s2 = y[:, d // 2:].std(1) + 1e-3
    return np.stack([m2 - m1, np.abs(d1).max(1), np.abs(d1).mean(1),
                     np.abs(d2).max(1), r.std(1), np.abs(r).max(1), zc,
                     lag1, np.log(s2 / s1), y.mean(1)], axis=1)


def fit(Z, y, rng, epochs):
    n, nf = Z.shape
    W1 = (rng.uniform(-1, 1, (nf, H)) * math.sqrt(6.0 / nf)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, 2)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(2, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            S = h @ W2 + b2
            S = S - S.max(1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return params


def logits(params, Z):
    W1, b1, W2, b2 = params
    a = Z @ W1 + b1
    h = np.maximum(a, 0)
    return h @ W2 + b2


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    nf = 10
    F = features(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)

    rng = np.random.default_rng(SEED)
    # tune the decision threshold on the last 20% (file order) using a model fit on the rest
    ntr = int(len(y) * 0.8)
    ptun = fit(Z[:ntr], y[:ntr], rng, EPOCHS)
    L = logits(ptun, Z[ntr:])
    best_t, best_acc = 0.5, -1.0
    for t in np.linspace(0.2, 0.8, 25):
        pred = (L[:, 1] > math.log(t / (1 - t))).astype(np.int64)
        acc = (pred == y[ntr:]).mean()
        if acc > best_acc:
            best_acc, best_t = acc, float(t)
    delta = math.log(best_t / (1 - best_t))

    params = fit(Z, y, rng, EPOCHS)
    W1, b1, W2, b2 = params
    b2 = b2.copy()
    b2[1] += np.float32(delta)

    out = struct.pack("<4i", MAGIC, nf, H, card["classes"])
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Feature-MLP family: ./infer weights.bin in.rec N
 * Reads weights (magic 0x46454131, nf, H, C; float32 mu[nf], sd[nf], W1[nf][H], b1[H],
 * W2[H][C], b2[C]), computes handcrafted anomaly features per 64-byte window, forward
 * pass through one ReLU layer, writes one byte per record: argmax class (first wins). */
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

#define NF 10
#define D 64

static void features(const unsigned char *xi, double *f) {
    double y[D], ma[D], r[D];
    for (int i = 0; i < D; i++) y[i] = xi[i] * (8.0 / 255.0) - 4.0;
    double m1 = 0, m2 = 0;
    for (int i = 0; i < D / 2; i++) m1 += y[i];
    for (int i = D / 2; i < D; i++) m2 += y[i];
    m1 /= D / 2; m2 /= D / 2;
    f[0] = m2 - m1;
    double mx1 = 0, sum1 = 0, mx2 = 0;
    for (int i = 0; i < D - 1; i++) {
        double a = fabs(y[i + 1] - y[i]);
        if (a > mx1) mx1 = a;
        sum1 += a;
        if (i < D - 2) {
            double b = fabs(y[i + 2] - 2 * y[i + 1] + y[i]);
            if (b > mx2) mx2 = b;
        }
    }
    f[1] = mx1;
    f[2] = sum1 / (D - 1);
    f[3] = mx2;
    /* 9-tap moving average with edge padding (matches training exactly) */
    double yp[D + 8];
    for (int i = 0; i < D + 8; i++) yp[i] = y[i < 4 ? 0 : (i > D + 3 ? D - 1 : i - 4)];
    for (int j = 0; j < D; j++) {
        double t = 0;
        for (int q = 0; q < 9; q++) t += yp[j + q];
        ma[j] = t / 9.0;
    }
    double s = 0;
    for (int j = 0; j < D; j++) { r[j] = y[j] - ma[j]; s += r[j]; }
    s /= D;
    double sr = 0, mxr = 0;
    for (int j = 0; j < D; j++) {
        r[j] -= s;
        sr += r[j] * r[j];
        if (fabs(r[j]) > mxr) mxr = fabs(r[j]);
    }
    f[4] = sqrt(sr / D);
    f[5] = mxr;
    int zc = 0;
    for (int j = 0; j < D - 1; j++) if (r[j] * r[j + 1] < 0) zc++;
    f[6] = (double)zc;
    double my = 0;
    for (int j = 0; j < D; j++) my += y[j];
    my /= D;
    double ab = 0, aa = 0, bb = 0;
    for (int j = 0; j < D - 1; j++) {
        double a = y[j] - my, b = y[j + 1] - my;
        ab += a * b; aa += a * a; bb += b * b;
    }
    f[7] = ab / (sqrt(aa * bb) + 1e-9);
    double s1 = 0, s2 = 0;
    for (int j = 0; j < D / 2; j++) s1 += y[j] * y[j];
    for (int j = D / 2; j < D; j++) s2 += y[j] * y[j];
    double v1 = sqrt(s1 / (D / 2)) + 1e-3, v2 = sqrt(s2 / (D / 2)) + 1e-3;
    f[8] = log(v2 / v1);
    f[9] = my;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf, H, C;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4); memcpy(&H, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (magic != 0x46454131 || nf != NF || C != 2 || H < 1 || H > 4096 ||
        nw != 16 + 4L * (3 * nf + (long)nf * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sd = mu + nf;
    const float *W1 = sd + nf, *b1 = W1 + (long)nf * H;
    const float *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF];
    float *h = malloc(sizeof(float) * H);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        double s0 = b2[0], s1 = b2[1];
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < NF; j++) a += ((f[j] - mu[j]) / sd[j]) * W1[(long)j * H + u];
            double hv = a > 0.0 ? a : 0.0;
            s0 += hv * W2[(long)u * C];
            s1 += hv * W2[(long)u * C + 1];
            h[u] = (float)hv;
        }
        (void)h;
        unsigned char best = s1 > s0 ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```