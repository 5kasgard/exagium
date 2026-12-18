```hypothesis
Family: label-linear-diff. A linear model on original, first-difference, and second-difference features (192 dims) from the 64-byte windows. Differences highlight spikes, level shifts, and frequency changes in the sinusoidal signal, which the plain linear model misses. If dev accuracy does not exceed label-linear, the anomalies are not better captured by local derivatives.
```
```python
"""label-linear-diff: linear model on original + first/second differences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x44494646, int32 d=64, feature_dim=192, C=2,
float32 mean[192], std[192], W[192*2], b[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x44494646  # 'DIFF'
D = 64
FEATURE_DIM = 192  # 64 original + 64 first diff + 64 second diff

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def make_features(X):  # X: (n, 64) uint8
    x = X.astype(np.float32)
    f0 = x
    f1 = np.diff(x, prepend=x[:, :1], axis=1)
    f2 = np.diff(f1, prepend=f1[:, :1], axis=1)
    return np.concatenate([f0, f1, f2], axis=1)  # (n, 192)

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    Z = make_features(X)  # (n, 192)
    n, k = Z.shape
    assert k == FEATURE_DIM

    # per-feature normalization
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd

    rng = np.random.default_rng(SEED)
    # linear model: W (192, 2), b (2)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    out = struct.pack("<4i", MAGIC, D, FEATURE_DIM, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-linear-diff infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24;
    if (magic != 0x44494646) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    int d = hd[1], feature_dim = hd[2], C = hd[3];
    if (d != 64 || feature_dim != 192 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * feature_dim * 2 + 4L * feature_dim * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(wb + 16);
    const float *std = mean + feature_dim;
    const float *W = std + feature_dim;
    const float *b = W + (long)feature_dim * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * feature_dim);
    float *score = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // original
        for (int j = 0; j < d; j++) feat[j] = (float)xi[j];
        // first diff
        feat[d] = 0.0f;
        for (int j = 1; j < d; j++) feat[d + j] = (float)xi[j] - (float)xi[j - 1];
        // second diff
        feat[2*d] = 0.0f;
        feat[2*d + 1] = 0.0f;
        for (int j = 2; j < d; j++) {
            float d1 = (float)xi[j] - (float)xi[j - 1];
            float d0 = (float)xi[j - 1] - (float)xi[j - 2];
            feat[2*d + j] = d1 - d0;
        }

        // normalize and compute scores
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int f = 0; f < feature_dim; f++) {
            float val = (feat[f] - mean[f]) / std[f];
            for (int c = 0; c < C; c++) score[c] += val * W[(long)f * C + c];
        }

        unsigned char best = 0;
        if (score[1] > score[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```