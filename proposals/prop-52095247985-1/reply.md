```hypothesis
label-diff: logistic regression on z-scored raw samples plus z-scored first and second
differences (191 features) and two global difference stats. Spikes, level shifts and
frequency changes break local sinusoidal smoothness, so differences expose anomalies far
more directly than label-linear's per-position raw bytes, at ~200 multiply-adds per item.
No gain shown if dev accuracy is not clearly above label-linear, e.g. at or below the
majority floor (~89.5% dev).
```

```python
"""label-diff: logistic regression on raw samples plus first/second differences.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1)
Features: z-scored x[j] (64), z-scored x[j]-x[j-1] (63),
z-scored x[j]-2x[j-1]+x[j-2] (62), z-scored max|diff| and mean|diff| (2): 191 features.
Hyperparameters are chosen on an internal 80/20 split of train.in (last 20% in file
order = the tuning split), then the model is retrained on all of train.in.
Exported: int32 magic 0x44494644, nfeat, nclass=2, reserved; float32 mean[nfeat],
std[nfeat], W[nfeat][2], b[2] (little-endian)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR_CAND = (1e-3, 3e-3)
L2_CAND = (1e-4, 1e-3)
BATCH = 64
EPOCHS = 100


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_features(xd):
    n = xd.shape[0]
    d1 = xd[:, 1:] - xd[:, :-1]
    d2 = xd[:, 2:] - 2.0 * xd[:, 1:-1] + xd[:, :-2]
    ad = np.abs(d1)
    g = np.concatenate([ad.max(axis=1, keepdims=True),
                        (ad.sum(axis=1, keepdims=True) / 63.0)], axis=1)
    return np.concatenate([xd, d1, d2, g], axis=1)


def fit(Z, y, lr, l2):
    n, k = Z.shape
    C = 2
    rng = np.random.default_rng(SEED)
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            sc = z @ W + b
            sc = sc - sc.max(axis=1, keepdims=True)
            P = np.exp(sc)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + l2 * W, g.sum(axis=0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= lr * (m / (1.0 - 0.9 ** t)) / (np.sqrt(v / (1.0 - 0.999 ** t)) + 1e-8)
    return W, b


def accuracy(Z, y, W, b):
    sc = Z @ W + b
    pred = sc.argmax(axis=1)
    return float((pred == y).mean())


def main():
    card = json.load(open(sys.argv[1]))
    D = int(card["input"]["bytes"]); C = int(card["classes"])
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    F = build_features(X.astype(np.float64))
    mu = F.mean(axis=0); sd = F.std(axis=0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Z = ((F - mu) / sd).astype(np.float32)
    cut = int(math.floor(0.8 * n))
    if cut < 1 or cut >= n:
        cut = n - 1 if n > 1 else 1
    Ztr, ytr = Z[:cut], y[:cut]
    Zva, yva = Z[cut:], y[cut:]
    best = None
    for lr in LR_CAND:
        for l2 in L2_CAND:
            W, b = fit(Ztr, ytr, lr, l2)
            acc = accuracy(Zva, yva, W, b)
            if best is None or acc > best[0]:
                best = (acc, lr, l2)
    _, lr, l2 = best
    W, b = fit(Z, y, lr, l2)
    out = struct.pack("<4i", 0x44494644, Z.shape[1], C, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-diff: logistic regression on raw samples plus first/second differences.
 * ./infer weights.bin in.rec N
 * Weights: int32 magic 0x44494644, nfeat, nclass=2, reserved;
 * float32 mean[nfeat], std[nfeat], W[nfeat][2], b[2].
 * Output: exactly N records, each one byte: the argmax class (ties: class 0). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (*n && fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = (uint32_t)buf[*pos] | ((uint32_t)buf[*pos + 1] << 8) |
                 ((uint32_t)buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + (long)k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {(unsigned char)(k & 255), (unsigned char)(k >> 8 & 255),
                          (unsigned char)(k >> 16 & 255), (unsigned char)(k >> 24)};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x44494644) { fprintf(stderr, "bad weights\n"); return 3; }
    int nfeat = hd[1], nclass = hd[2];
    if (nclass != 2 || nfeat != 191) { fprintf(stderr, "bad weights shape\n"); return 3; }
    long expect = 16 + 4L * (2L * nfeat + (long)nfeat * nclass + (long)nclass);
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mean = (const float *)(hd + 4);
    const float *stdv = mean + nfeat;
    const float *W = stdv + nfeat;
    const float *b = W + (long)nfeat * nclass;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *f = malloc(sizeof(float) * (size_t)nfeat);
    if (!f) { fprintf(stderr, "alloc fail\n"); return 3; }
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        float xv[64];
        for (int j = 0; j < 64; j++) xv[j] = (float)xi[j];
        for (int j = 0; j < 64; j++) f[j] = (xv[j] - mean[j]) / stdv[j];
        float maxd = 0.0f, sumd = 0.0f;
        for (int j = 1; j < 64; j++) {
            float d = xv[j] - xv[j - 1];
            f[64 + j - 1] = (d - mean[64 + j - 1]) / stdv[64 + j - 1