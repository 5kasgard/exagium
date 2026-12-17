```hypothesis
Family: label-diff-linear (linear classifier on raw bytes, first differences, and second differences).
Why: Anomalies (spike, level shift, frequency change) produce large local derivatives. A linear model on these 189 features captures them with few parameters and minimal inference overhead.
Failure indicator: Dev accuracy not above label-linear (which uses only raw bytes) or inference cost per item significantly higher.
```

```python
"""label-diff-linear: linear model on raw, first-diff, second-diff features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x4449464C, nfeat, nclass, d; float32 mean[nfeat], std[nfeat], W[nfeat][nclass], b[nclass]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X_bytes.shape
    assert d == 64

    # Build features: raw (64), first diff (63), second diff (62) = 189
    X = X_bytes.astype(np.float64)
    feat_raw = X
    feat_diff1 = X[:, 1:] - X[:, :-1]
    feat_diff2 = X[:, 2:] - 2 * X[:, 1:-1] + X[:, :-2]
    Z = np.concatenate([feat_raw, feat_diff1, feat_diff2], axis=1).astype(np.float64)
    nfeat = Z.shape[1]
    assert nfeat == 189

    # Normalize each feature
    mean = Z.mean(axis=0)
    std = Z.std(axis=0)
    std[std == 0] = 1.0
    Z = (Z - mean) / std
    Z = Z.astype(np.float32)

    # Linear model (logistic regression)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (nfeat, C)) * math.sqrt(6.0 / nfeat)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Write weights
    magic = 0x4449464C  # "DIFL"
    out = struct.pack("<4i", magic, nfeat, C, d)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-diff-linear inference: ./infer weights.bin in.rec N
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
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x4449464C) { fprintf(stderr, "bad magic\n"); return 3; }
    int nfeat = (int)hd[1], C = (int)hd[2], d = (int)hd[3];
    if (d != 64 || C != 2 || nfeat != 189) { fprintf(stderr, "bad header dims\n"); return 3; }
    size_t expected = 16 + (size_t)nfeat * 4 * 2 + (size_t)nfeat * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *mean = (float *)(wb + 16);
    float *std  = mean + nfeat;
    float *W    = std + nfeat;
    float *b    = W + (size_t)nfeat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[189];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // raw features
        for (int j = 0; j < 64; j++) {
            float val = (float)xi[j];
            feat[j] = (val - mean[j]) / std[j];
        }
        // first differences
        for (int j = 0; j < 63; j++) {
            float val = (float)xi[j+1] - (float)xi[j];
            feat[64 + j] = (val - mean[64 + j]) / std[64 + j];
        }
        // second differences
        for (int j = 0; j < 62; j++) {
            float val = (float)xi[j+2] - 2.0f * (float)xi[j+1] + (float)xi[j];
            feat[127 + j] = (val - mean[127 + j]) / std[127 + j];
        }

        // linear classification
        scores[0] = b[0]; scores[1] = b[1];
        for (int f = 0; f < nfeat; f++) {
            scores[0] += feat[f] * W[f * 2 + 0];
            scores[1] += feat[f] * W[f * 2 + 1];
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```