```hypothesis
Family: label-ano3 (handcrafted temporal features + tiny ReLU MLP).
Features are the raw byte values plus first and second differences at each of the 64 positions (192 features),
each z-scored with training-set per-feature mean/std stored in the weights. A single ReLU hidden layer
(H=12) with a 2-way softmax head, Adam, fixed seed, is trained on these features.
Rationale: injected anomalies are local events — spikes give huge second differences, level shifts give
large first differences, frequency changes raise local first-difference energy — so a small net on these
features should beat the raw-value linear table (label-linear, 0.9595) because differencing separates the
anomaly types from the smooth sinusoid background, while keeping inference cheap (~2.3k MACs/item).
Failure signal: if dev accuracy stays near the majority floor (0.895) or below ~0.96, the features are not
capturing the anomaly types on held-out data and the family should be dropped.
```

```python
"""label-ano3: raw bytes + first/second differences (192 features), z-scored, small ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 7, single thread)
Weights: int32 magic 0x414E4631, int32 H; float32 mu[192], sd[192], W1[192][H], b1[H], W2[H][2], b2[2].
Feature order: x[0..63], d1[0..63], d2[0..63]; d1[0]=0, d2[0]=d2[1]=0 (as in training and infer.c)."""
import json, math, struct, sys

import numpy as np

H = 12
SEED, LR, L2, BATCH, EPOCHS = 7, 3e-3, 1e-4, 64, 150


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64)
    d1 = np.zeros_like(x)
    d1[:, 1:] = x[:, 1:] - x[:, :-1]
    d2 = np.zeros_like(x)
    d2[:, 2:] = d1[:, 2:] - d1[:, 1:-1]
    return np.concatenate([x, d1, d2], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    F = feats(X)                       # (n, 192)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)

    rng = np.random.default_rng(SEED)
    d = Z.shape[1]
    W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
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
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            S = h @ W2 + b2
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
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

    D = 64
    out = struct.pack("<2i", 0x414E4631, H)
    out += mu.astype("<f4").tobytes()          # 3*64
    out += sd.astype("<f4").tobytes()          # 3*64
    out += W1.astype("<f4").tobytes()          # 192*H
    out += b1.astype("<f4").tobytes()          # H
    out += W2.astype("<f4").tobytes()          # H*2
    out += b2.astype("<f4").tobytes()          # 2
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-ano3 inference: ./infer weights.bin in.rec N
 * Features: x[j], d1[j]=x[j]-x[j-1] (d1[0]=0), d2[j]=d1[j]-d1[j-1] (d2[0]=d2[1]=0),
 * each z-scored by stored train mu/sd; ReLU MLP with H hidden units; argmax class (first max wins).
 * Weights: int32 magic 0x414E4631, int32 H; float32 mu[192], sd[192], W1[192][H], b1[H], W2[H][2], b2[2]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF (3 * D)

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
    if (nw < 8 || hd[0] != 0x414E4631) { fprintf(stderr, "bad weights\n"); return 3; }
    int H = hd[1], C = 2;
    if (H < 1 || H > 4096) { fprintf(stderr, "bad weights\n"); return 3; }
    long expect = 8L + 4L * (NF + NF + (long)NF * H + H + (long)H * C + C);
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 2);
    const float *sd = mu + NF;
    const float *W1 = sd + NF;
    const float *b1 = W1 + (long)NF * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * NF);
    float *h = malloc(sizeof(float) * H);
    float raw[D];
    unsigned char best;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        for (int j = 0; j < D; j++) raw[j] = (float)xi[j];
        for (int j = 0; j < D; j++) z[j] = (raw[j] - mu[j]) / sd[j];
        for (int j = 0; j < D; j++) {
            float d1 = j > 0 ? raw[j] - raw[j - 1] : 0.0f;
            z[D + j] = (d1 - mu[D + j]) / sd[D + j];
        }
        for (int j = 0; j < D; j++) {
            float d1j = j > 0 ? raw[j] - raw[j - 1] : 0.0f;
            float d1p = j > 1 ? raw[j - 1] - raw[j - 2] : 0.0f;
            float d2 = j > 1 ? d1j - d1p : 0.0f;
            z[2 * D + j] = (d2 - mu[2 * D + j]) / sd[2 * D + j];
        }
        for (int u = 0; u < H; u++) {
            float a = b1[u];
            for (int j = 0; j < NF; j++) a += z[j] * W1[(long)j * H + u];
            h[u] = a > 0.0f ? a : 0.0f;
        }
        float s0 = b2[0], s1 = b2[1];
        for (int u = 0; u < H; u++) {
            s0 += h[u] * W2[(long)u * C + 0];
            s1 += h[u] * W2[(long)u * C + 1];
        }
        best = s1 > s0 ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```