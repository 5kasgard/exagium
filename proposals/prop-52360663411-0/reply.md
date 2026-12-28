```hypothesis
Family: label-sigfeat-mlp — a small MLP over engineered signal features (raw samples, first and
second differences, per-window mean/std, and signed cos/sin DFT coefficients for k=1..8 cycles
per 64-sample window), trained with Adam in numpy and exported as dense float32 weights.
Why: the three anomaly types have crisp signatures — spikes/level shifts appear in first/second
differences, frequency changes appear as energy moving across DFT frequencies — while the base
sinusoid is low-frequency and smooth. Differences and spectrum features make these near-linearly
separable, and the ReLU layer captures residual nonlinearity, so it should beat label-linear,
which sees only per-byte z-scores of raw samples and cannot cheaply express derivative/spectral
tests. Cost stays low: ~207 features x 64 hidden units per item, computed in C.
Disconfirming result: dev accuracy at or below label-linear's (majority floor 0.895), or no gain
despite the extra features, would show the engineered features add nothing here.
```

```python
"""label-sigfeat-mlp: MLP over engineered signal features for 64-sample ordinal windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features per window: 64 raw samples, 63 first diffs, 62 second diffs, window mean, window std,
and signed cos/sin DFT coefficients for k=1..8 (cycles per window). All standardized by training
mean/sd. One ReLU hidden layer (H=64) + softmax, Adam lr 3e-3, L2 1e-4, minibatch 64.
weights.bin: int32 magic 0x53464D31, F, H, C; float32 mean[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, EPOCHS = 1, 64, 3e-3, 1e-4, 64, 60
MAGIC = 0x53464D31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    # X: (n, 64) uint8 -> float feature matrix (n, F)
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, n=2, axis=1)
    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    t = np.arange(x.shape[1], dtype=np.float64)
    spec = []
    for k in range(1, 9):
        ang = 2.0 * math.pi * k * t / x.shape[1]
        spec.append((np.cos(ang)[None, :] * x).sum(axis=1, keepdims=True))
        spec.append((np.sin(ang)[None, :] * x).sum(axis=1, keepdims=True))
    return np.concatenate([x, d1, d2, mean, std] + spec, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Zraw = features(X)
    mu, sd = Zraw.mean(0), Zraw.std(0)
    sd[sd < 1e-12] = 1.0
    Z = ((Zraw - mu) / sd).astype(np.float32)
    n, F = Z.shape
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
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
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
/* label-sigfeat-mlp: ./infer weights.bin in.rec N
 * Recomputes the engineered features (samples, diffs, mean/std, DFT k=1..8) in double,
 * standardizes with stored mean/sd, runs the ReLU MLP, outputs the argmax class byte
 * (first max wins). Format: int32 magic 0x53464D31, F, H, C; float32 mean[F], sd[F],
 * W1[F][H], b1[H], W2[H][C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NK 8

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    long expect = 16 + 4L * (2L * F + (long)F * H + H + (long)H * C + C);
    if (F < 1 || H < 1 || C < 1 || C > 256 || nw != expect) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    if (F != D + (D - 1) + (D - 2) + 2 + 2 * NK) { fprintf(stderr, "bad feature count\n"); return 3; }

    double cosv[NK][D], sinv[NK][D];
    for (int k = 0; k < NK; k++)
        for (int t = 0; t < D; t++) {
            double ang = 2.0 * M_PI * (k + 1) * t / D;
            cosv[k][t] = cos(ang); sinv[k][t] = sin(ang);
        }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *z = malloc(sizeof(double) * F);
    double *a = malloc(sizeof(double) * H);
    double *sc = malloc(sizeof(double) * C);
    unsigned char ob = 0;

    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double xv[D], d1[D - 1], d2[D - 2];
        for (int t = 0; t < D; t++) xv[t] = xi[t] * (8.0 / 255.0) - 4.0;
        for (int t = 0; t < D - 1; t++) d1[t] = xv[t + 1] - xv[t];
        for (int t = 0; t < D - 2; t++) d2[t] = d1[t + 1] - d1[t];
        double m = 0.0, s = 0.0;
        for (int t = 0; t < D; t++) m += xv[t];
        m /= D;
        for (int t = 0; t < D; t++) { double dv = xv[t] - m; s += dv * dv; }
        s = sqrt(s / D);
        int f = 0;
        for (int t = 0; t < D; t++) z[f++] = xv[t];
        for (int t = 0; t < D - 1; t++) z[f++] = d1[t];
        for (int t = 0; t < D - 2; t++) z[f++] = d2[t];
        z[f++] = m; z[f++] = s;
        for (int kk = 0; kk < NK; kk++) {
            double cr = 0.0, sr = 0.0;
            for (int t = 0; t < D; t++) { cr += cosv[kk][t] * xv[t]; sr += sinv[kk][t] * xv[t]; }
            z[f++] = cr; z[f++] = sr;
        }
        for (int j = 0; j < F; j++) z[j] = (z[j] - (double)mu[j]) / (double)sd[j];
        for (int u = 0; u < H; u++) {
            double acc = (double)b1[u];
            const float *w = W1 + (long)u;
            for (int j = 0; j < F; j++) acc += z[j] * (double)w[(long)j * H];
            a[u] = acc > 0.0 ? acc : 0.0;
        }
        for (int c = 0; c < C; c++) {
            double acc = (double)b2[c];
            const float *w = W2 + (long)c;
            for (int u = 0; u < H; u++) acc += a[u] * (double)w[(long)u * C];
            sc[c] = acc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```