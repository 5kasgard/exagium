```hypothesis
Family: label-sigfeat — a temporal-signal feature family. Instead of learning from raw byte indices,
we invert the card's byte quantization back to signal units and compute engineered features: the raw
series, first and second differences (spike and level-shift detectors), and summary statistics
(half-mean shift, std, max |d1|, max |d2|, zero-crossing count of d1, range) that target the three
injected anomaly types (spike, +6sd level shift, frequency change). A one-hidden-layer ReLU MLP
(H=32, Adam, deterministic seed) is trained on these normalized features and exported as plain
float matrices; infer.c recomputes the identical features in double precision and runs the MLP.
Why: spikes/level shifts/frequency changes are nearly linearly separable in derivative/summary
space, so this should beat a linear model on raw byte tables (label-linear), at similar or lower
cost (~200 flops/item). Falsification: if dev accuracy of this family is <= label-linear's, the
handcrafted features add nothing over raw-byte tables and the family is dropped.
```

```python
"""label-sigfeat: temporal-signal feature family for the anomaly task (and any fixed-size ordinal byte task).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per window of d bytes: bytes inverted to signal units v = b*8/255 - 4, then
[v (d), d1 = diff(v) (d-1), d2 = diff(d1) (d-2), mean(v[:d/2])-mean(v[d/2:]), std(v),
 max|d1|, max|d2|, zero-crossings of d1, max(v)-min(v)]  -> D = 3*d + 5 features, z-scored by train stats.
One ReLU hidden layer (H=32), softmax, Adam lr 3e-3, L2 1e-4, minibatch 64, epochs min(100, ceil(600000/n)).
weights.bin: int32 magic 0x53464731, D, H, C; float32 mu[D], sd[D], W1[D*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53464731


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Xb):
    v = Xb.astype(np.float64) * 8.0 / 255.0 - 4.0
    d1 = np.diff(v, axis=1)
    d2 = np.diff(d1, axis=1)
    half = v.shape[1] // 2
    e = np.stack([
        v[:, :half].mean(axis=1) - v[:, half:].mean(axis=1),
        v.std(axis=1),
        np.abs(d1).max(axis=1),
        np.abs(d2).max(axis=1),
        (np.sign(d1[:, 1:]) * np.sign(d1[:, :-1]) < 0).sum(axis=1).astype(np.float64),
        v.max(axis=1) - v.min(axis=1),
    ], axis=1)
    return np.concatenate([v, d1, d2, e], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(Xb)
    n, D = F.shape
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / D)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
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
                m, v2 = state[i]
                m *= 0.9; m += 0.1 * gr
                v2 *= 0.999; v2 += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v2 / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, D, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigfeat inference: ./infer weights.bin in.rec N
 * Recomputes the same features as train.py (see there) in double precision, runs the MLP,
 * writes one output byte (argmax class, first max wins) per input record. */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53464731) { fprintf(stderr, "bad weights\n"); return 3; }
    int D = hd[1], H = hd[2], C = hd[3];
    if (D < 1 || H < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * D + (long)D * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + D, *W1 = sd + D, *b1 = W1 + (long)D * H;
    const float *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *F = malloc(sizeof(double) * D), *h = malloc(sizeof(double) * H);
    double *s = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        int d = (D - 5) / 3;
        if ((int)k != d || D != 3 * d + 5) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double halfmean = 0.0, restmean = 0.0;
        for (int j = 0; j < d; j++) {
            F[j] = xi[j] * 8.0 / 255.0 - 4.0;
            if (j < d / 2) halfmean += F[j]; else restmean += F[j];
        }
        for (int j = 0; j < d - 1; j++) F[d + j] = F[j + 1] - F[j];
        for (int j = 0; j < d - 2; j++) F[d + d - 1 + j] = F[d + j + 1] - F[d + j];
        double mean = 0.0, m2 = 0.0, mx = F[0], mn = F[0];
        for (int j = 0; j < d; j++) {
            mean += F[j]; m2 += F[j] * F[j];
            if (F[j] > mx) mx = F[j];
            if (F[j] < mn) mn = F[j];
        }
        mean /= d; m2 = m2 / d - mean * mean;
        double ad1max = 0.0, ad2max = 0.0;
        int zc = 0;
        for (int j = 0; j < d - 1; j++) {
            if (fabs(F[d + j]) > ad1max) ad1max = fabs(F[d + j]);
            if (j < d - 2 && fabs(F[d + d - 1 + j]) > ad2max) ad2max = fabs(F[d + d - 1 + j]);
            if (j < d - 2) {
                int s1 = (F[d + j] > 0) - (F[d + j] < 0);
                int s2 = (F[d + j + 1] > 0) - (F[d + j + 1] < 0);
                if (s1 * s2 < 0) zc++;
            }
        }
        int off = 3 * d - 5;
        F[off + 0] = halfmean / (d / 2) - restmean / (d - d / 2);
        F[off + 1] = sqrt(m2 > 0 ? m2 : 0);
        F[off + 2] = ad1max;
        F[off + 3] = ad2max;
        F[off + 4] = (double)zc;
        F[off + 5] = mx - mn;
        for (int j = 0; j < D; j++) {
            double sdv = sd[j] > 0 ? sd[j] : 1.0;
            F[j] = (F[j] - mu[j]) / sdv;
        }
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            const float *w = W1 + (long)u;
            for (int j = 0; j < D; j++) a += F[j] * w[(long)j * H];
            h[u] = a > 0 ? a : 0;
        }
        int best = 0;
        for (int c = 0; c < C; c++) {
            double sc = b2[c];
            for (int u = 0; u < H; u++) sc += h[u] * W2[(long)u * C + c];
            s[c] = sc;
            if (sc > s[best]) best = c;
        }
        unsigned char ob = (unsigned char)best;
        put_rec(stdout, &ob, 1);
    }
    return 0;
}
```