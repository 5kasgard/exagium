```hypothesis
Family: label-deriv-linear (derivative-augmented linear). Anomalies (spikes, level shifts, frequency changes) create large local derivatives in otherwise smooth sinusoids. A linear model on [original, 1st diff, 2nd diff] features (192 dims, z-scored per position) should detect these with higher accuracy than raw-byte linear, at similar inference cost (~400 FMA/item). Failure mode: if quantization to bytes destroys derivative signal or if anomalies don't manifest in derivatives.
```
```python
"""label-deriv-linear: linear classifier on original + 1st/2nd differences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights: magic 0x4445524C, nfeat=192, nclass=2; float32 mean[192], inv_std[192], W[192][2], b[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4445524C  # "DERL"
NFEAT = 192  # 64 original + 64 diff1 + 64 diff2
NCLASS = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def make_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f0 = X.astype(np.float32)  # (n, 64)
    f1 = np.zeros((n, 64), np.float32)
    f1[:, 1:] = X[:, 1:].astype(np.float32) - X[:, :-1].astype(np.float32)
    f2 = np.zeros((n, 64), np.float32)
    f2[:, 2:] = f1[:, 2:] - f1[:, 1:-1]
    return np.concatenate([f0, f1, f2], axis=1)  # (n, 192)


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = make_features(X)
    n, d = F.shape
    assert d == NFEAT

    rng = np.random.default_rng(SEED)
    # z-score per feature on full train
    mean = F.mean(axis=0).astype(np.float32)
    std = F.std(axis=0).astype(np.float32)
    inv_std = 1.0 / (std + 1e-8)
    Z = (F - mean) * inv_std  # (n, 192) float32

    # logistic regression (2-class) with Adam
    W = (rng.uniform(-1, 1, (NFEAT, NCLASS)) * math.sqrt(6.0 / NFEAT)).astype(np.float32)
    b = np.zeros(NCLASS, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<3i", MAGIC, NFEAT, NCLASS)
    out += mean.astype("<f4").tobytes()
    out += inv_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-deriv-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Features: orig[64], diff1[64], diff2[64] (zero-padded).
 * Weights: magic 0x4445524C, nfeat=192, nclass=2; float32 mean[192], inv_std[192], W[192][2], b[2]. */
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
    float *hd = (float *)slurp(argv[1], &nw);
    if (nw < 12 || *(int32_t *)hd != 0x4445524C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t *hdi = (int32_t *)hd;
    int nfeat = hdi[1], nclass = hdi[2];
    if (nfeat != 192 || nclass != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 12 + (size_t)nfeat * 4 * 2 + (size_t)nfeat * nclass * 4 + nclass * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = hd + 3;
    const float *inv_std = mean + nfeat;
    const float *W = inv_std + nfeat;
    const float *b = W + (size_t)nfeat * nclass;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[192], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // orig
        for (int j = 0; j < 64; j++) feat[j] = (float)xi[j];
        // diff1
        feat[64] = 0.0f;
        for (int j = 1; j < 64; j++) feat[64 + j] = (float)xi[j] - (float)xi[j - 1];
        // diff2
        feat[128] = feat[129] = 0.0f;
        for (int j = 2; j < 64; j++) feat[128 + j] = feat[64 + j] - feat[64 + j - 1];

        // z-score and linear
        score[0] = b[0]; score[1] = b[1];
        for (int j = 0; j < nfeat; j++) {
            float f = (feat[j] - mean[j]) * inv_std[j];
            score[0] += f * W[(size_t)j * 2 + 0];
            score[1] += f * W[(size_t)j * 2 + 1];
        }
        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```