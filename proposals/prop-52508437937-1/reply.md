```hypothesis
Family: feat-mlp-lite — a hand-crafted temporal-feature MLP. For each 64-byte window, infer.c computes 189 cheap features on the fly (raw samples, first differences, second differences), standardizes them with train-time statistics, and runs one small ReLU hidden layer (H=24) to a 2-way softmax; train.py learns it with Adam in numpy.

Why it should do well: spikes and level shifts are directly visible in first differences (large |dx|), and frequency changes change the local curvature captured by second differences. Feature engineering replaces the deep conv/resid stacks that dominate the failed-idea list, so the model is tiny, stable, and deterministic. Expected cost is ~189*24*2 + 24*2 ≈ 9-10k instructions/item, near the 7860 (spec) point of the front but with the engineered features that pushed feat-mlp to 0.986.

Failure mode that would refute it: dev accuracy at or below the label-linear baseline (~0.96) would show the hand features add nothing over the raw-byte linear table, or that the small hidden layer underfits the frequency-change class.
```

```python
"""feat-mlp-lite: hand-crafted temporal features + one ReLU layer, for the anomaly label task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per window of d bytes: raw x (d), first differences (d-1), second differences (d-2), standardized
by train mean/std. One hidden ReLU layer (H fixed), softmax, Adam lr 3e-3, L2 1e-4, minibatch 64.
Weights: int32 magic 0x464D4C31, d, F, H, C; float32 mu[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C]."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, math, struct, sys

import numpy as np

H = 24
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 800000, 120
MAGIC = 0x464D4C31  # "FML1"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float32)
    dx = np.diff(x, axis=1)
    ddx = np.diff(dx, axis=1)
    return np.concatenate([x, dx, ddx], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = feats(X[:1]).shape[1]
    Z = feats(X)
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0.0] = 1.0
    Z = ((Z - mu) / sd).astype(np.float32)
    n = Z.shape[0]
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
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
    out = struct.pack("<5i", MAGIC, d, F, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += params[0].astype("<f4").tobytes() + params[1].astype("<f4").tobytes()
    out += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-mlp-lite: ./infer weights.bin in.rec N
 * Features per d-byte record: raw bytes, first diffs, second diffs; standardize with train mu/sd;
 * one ReLU hidden layer; argmax class. Weights format: see train.py. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 4096
#define MAXH 256
#define MAXC 256

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 || memcmp(wb, "FML1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, F, H, C;
    memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4); memcpy(&H, wb + 12, 4); memcpy(&C, wb + 16, 4);
    if (d < 2 || d > MAXD || F != d + (d - 1) + (d - 2) || H < 1 || H > MAXH || C < 1 || C > MAXC) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long expect = 20 + 4L * (2L * F + (long)F * H + H + (long)H * C + C);
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 20);
    const float *sd = mu + F;
    const float *W1 = sd + F;
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[MAXD + 2 * (MAXD - 1)];
    float hid[MAXH], sc[MAXC];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); exit(3); }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); exit(3); }
        const unsigned char *r = x + pos + 4; pos += 4 + k;
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        int f = 0;
        for (int j = 0; j < d; j++) feat[f++] = (float)r[j];
        for (int j = 0; j + 1 < d; j++) feat[f++] = (float)(r[j + 1] - r[j]);
        for (int j = 0; j + 2 < d; j++) feat[f++] = (float)((r[j + 2] - r[j + 1]) - (r[j + 1] - r[j]));
        for (int u = 0; u < H; u++) {
            float a = b1[u];
            const float *w = W1 + (long)u;
            for (int q = 0; q < F; q++) a += (feat[q] - mu[q]) / sd[q] * w[(long)q * H];
            hid[u] = a > 0.0f ? a : 0.0f;
        }
        int best = 0;
        for (int c = 0; c < C; c++) {
            float s = b2[c];
            for (int u = 0; u < H; u++) s += hid[u] * W2[(long)u * C + c];
            sc[c] = s;
            if (sc[c] > sc[best]) best = c;
        }
        unsigned char out = (unsigned char)best;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```