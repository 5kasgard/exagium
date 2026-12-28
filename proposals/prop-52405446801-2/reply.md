```hypothesis
Family: feat-resid-mlp — hand-crafted temporal features fed to a small ReLU MLP.
Features per 64-byte window: the z-ready byte levels (64), first differences (63, catches spikes
and level shifts), second differences (62, catches frequency changes), plus four aggregates:
max |s - mean(s)| (outlier spike), mean |d| (frequency energy), max sliding 4-sum of |d|
(sustained shift), and std(s) (dispersion). These match the three injected anomaly types
directly, so a tiny H=12 MLP on ~193 standardized features should beat label-linear
(which must learn position-wise weights and cannot see position-free spikes/frequency shifts),
while costing only ~3k instructions/item — near the featlog point (0.9705 @ 4433) but more
accurate, aiming at the spec point (0.9810 @ 7860) or better at lower cost.
Falsified if dev accuracy <= label-linear's or if the C/Python feature mismatch degrades it.
```

```python
"""feat-resid-mlp: hand-crafted temporal features + small ReLU MLP for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per 64-byte window: byte levels minus 127.5 (64), first differences (63), second differences
(62), max |s-mean(s)|, mean |d|, max sliding 4-sum of d, std(s)  ->  F = 193. Standardized by training
stats. H hidden ReLU units, softmax cross-entropy, Adam lr 3e-3, L2 1e-4, minibatch 64,
epochs min(100, ceil(600000/n)). Weights: int32 magic 0x46524D31, F, H, C; float32 mu[F], sd[F],
W1[F*H] row-major, b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 12
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46524D31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    """X: (n, 64) uint8 -> (n, 193) float64 features (must mirror infer.c exactly)."""
    n, dlen = X.shape
    s = X.astype(np.float64) - 127.5
    d = np.diff(X.astype(np.float64), axis=1)          # (n, dlen-1)
    dd = np.diff(d, axis=1)                             # (n, dlen-2)
    parts = [s, d, dd]
    m = s.mean(axis=1, keepdims=True)
    parts.append(np.abs(s - m).max(axis=1, keepdims=True))
    parts.append(np.abs(d).mean(axis=1, keepdims=True))
    c = np.cumsum(np.concatenate([np.zeros((n, 1)), d], axis=1), axis=1)
    w4 = np.abs(c[:, 4:] - c[:, :-4]).max(axis=1, keepdims=True)
    parts.append(w4)
    parts.append(s.std(axis=1, keepdims=True))
    return np.concatenate(parts, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    dbytes = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, dbytes)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)
    f = feats(X)
    F = f.shape[1]
    mu = f.mean(axis=0)
    sd = f.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((f - mu) / sd).astype(np.float32)
    n, k = Z.shape
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy = Z[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            a = z @ W1 + b1
            h = np.maximum(a, 0)
            g = sg(h @ W2 + b2)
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
    out = struct.pack("<4i", MAGIC, F, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-resid-mlp: ./infer weights.bin in.rec N
 * Features per 64-byte record (mirror of train.py feats): s[j]=b[j]-127.5 (64), d[j]=b[j+1]-b[j]
 * (63), dd[j]=d[j+1]-d[j] (62), max|s-mean(s)|, mean|d|, max |sliding 4-sum of d|, std(s) -> F=193.
 * Then z=(f-mu)/sd, hidden relu(z@W1+b1), scores h@W2+b2, argmax first max wins.
 * Weights: int32 magic 0x46524D31, F, H, C; float32 mu[F], sd[F], W1[F*H], b1[H], W2[H*C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DW 64
#define MAGIC 0x46524D31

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

static void features(const unsigned char *b, double *f) {
    double s[DW], d[DW - 1], c[DW + 1];
    double m = 0.0;
    for (int j = 0; j < DW; j++) { s[j] = (double)b[j] - 127.5; m += s[j]; }
    m /= DW;
    for (int j = 0; j < DW - 1; j++) d[j] = (double)b[j + 1] - (double)b[j];
    for (int j = 0; j < DW; j++) f[j] = s[j];
    for (int j = 0; j < DW - 1; j++) f[DW + j] = d[j];
    for (int j = 0; j < DW - 2; j++) f[2 * DW - 1 + j] = d[j + 1] - d[j];
    int base = 3 * DW - 2; /* 189 */
    double mx = 0.0;
    for (int j = 0; j < DW; j++) { double a = fabs(s[j] - m); if (a > mx) mx = a; }
    f[base] = mx;
    double ad = 0.0;
    for (int j = 0; j < DW - 1; j++) ad += fabs(d[j]);
    f[base + 1] = ad / (DW - 1);
    c[0] = 0.0;
    for (int j = 0; j < DW - 1; j++) c[j + 1] = c[j] + d[j];
    double w4 = 0.0;
    for (int i = 0; i <= DW - 5; i++) { double a = fabs(c[i + 4] - c[i]); if (a > w4) w4 = a; }
    f[base + 2] = w4;
    double v = 0.0;
    for (int j = 0; j < DW; j++) v += (s[j] - m) * (s[j] - m);
    f[base + 3] = sqrt(v / DW);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = (int32_t)(wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24);
    int32_t F = (int32_t)(wb[4] | wb[5] << 8 | wb[6] << 16 | (uint32_t)wb[7] << 24);
    int32_t H = (int32_t)(wb[8] | wb[9] << 8 | wb[10] << 16 | (uint32_t)wb[11] << 24);
    int32_t C = (int32_t)(wb[12] | wb[13] << 8 | wb[14] << 16 | (uint32_t)wb[15] << 24);
    if (magic != MAGIC || F != 3 * DW - 2 + 4 || H < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * ((long)F + F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + F;
    const float *W1 = sd + F;
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * (size_t)F);
    double *z = malloc(sizeof(double) * (size_t)F);
    float *h = malloc(sizeof(float) * (size_t)H);
    float *sc = malloc(sizeof(float) * (size_t)C);
    unsigned char out1;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != DW) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, DW); return 3; }
        features(xi, f);
        for (int j = 0; j < F; j++) z[j] = (f[j] - (double)mu[j]) / (double)sd[j];
        for (int u = 0; u < H; u++) {
            double a = (double)b1[u];
            const float *w = W1 + u;
            for (int j = 0; j < F; j++) a += z[j] * (double)w[(long)j * H];
            h[u] = a > 0.0 ? (float)a : 0.0f;
        }
        for (int cl = 0; cl < C; cl++) sc[cl] = b2[cl];
        for (int u = 0; u < H; u++)
            for (int cl = 0; cl < C; cl++) sc[cl] += h[u] * W2[(long)u * C + cl];
        unsigned char best = 0;
        for (int cl = 1; cl < C; cl++) if (sc[cl] > sc[best]) best = (unsigned char)cl;
        out1 = best;
        put_rec(stdout, &out1, 1);
    }
    return 0;
}
```