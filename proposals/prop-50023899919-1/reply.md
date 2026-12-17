```hypothesis
Family: label-diff — linear model on raw bytes plus first/second differences.
Why: anomalies (spike, level shift, frequency change) create sharp signatures in
differences that raw bytes smear; a linear model on 189 normalized features
(raw 64 + diff1 63 + diff2 62) captures these with near-linear cost.
Failure: if dev accuracy ≤ label-linear (≈0.95) or instructions/item > 2× linear.
```

```python
"""label-diff: linear model on raw bytes + first/second differences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x44494646, d, nfeat, C; float32 W[nfeat*C], b[C], mean[nfeat], std[nfeat]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x44494646  # 'DIFF'
NFEAT = 189  # 64 raw + 63 diff1 + 62 diff2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    assert d == 64

    # Build features: raw, diff1, diff2
    Xf = X.astype(np.float64)
    diff1 = Xf[:, 1:] - Xf[:, :-1]           # (n, 63)
    diff2 = Xf[:, 2:] - 2*Xf[:, 1:-1] + Xf[:, :-2]  # (n, 62)
    feats = np.hstack([Xf, diff1, diff2])    # (n, 189)
    assert feats.shape[1] == NFEAT

    # Normalize per feature
    mean = feats.mean(axis=0)
    std = feats.std(axis=0)
    std[std == 0] = 1.0
    Z = ((feats - mean) / std).astype(np.float32)

    # Logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = np.zeros((NFEAT, C), np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            # Adam update
            mW = 0.9 * mW + 0.1 * grad_W
            vW = 0.999 * vW + 0.001 * grad_W * grad_W
            mb = 0.9 * mb + 0.1 * grad_b
            vb = 0.999 * vb + 0.001 * grad_b * grad_b
            mW_hat = mW / (1 - 0.9 ** t)
            vW_hat = vW / (1 - 0.999 ** t)
            mb_hat = mb / (1 - 0.9 ** t)
            vb_hat = vb / (1 - 0.999 ** t)
            W -= LR * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= LR * mb_hat / (np.sqrt(vb_hat) + 1e-8)

    # Write weights
    out = struct.pack("<4i", MAGIC, d, NFEAT, C)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-diff inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Features: 64 raw + 63 diff1 + 62 diff2 = 189.
 * Weights: magic 0x44494646, d=64, nfeat=189, C=2; float32 W[nfeat*C], b[C], mean[nfeat], std[nfeat].
 * Output: one byte per record (class 0 or 1). */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x44494646) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], nfeat = hd[2], C = hd[3];
    if (d != 64 || nfeat != 189 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)nfeat * C + C + nfeat + nfeat);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W = (const float *)(hd + 4);
    const float *b = W + (long)nfeat * C;
    const float *mean = b + C;
    const float *std = mean + nfeat;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * nfeat);
    float *score = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // raw features (0..63)
        for (int j = 0; j < 64; j++) {
            float val = (float)xi[j];
            feat[j] = (val - mean[j]) / std[j];
        }
        // diff1 features (64..126)
        for (int j = 0; j < 63; j++) {
            float val = (float)xi[j + 1] - (float)xi[j];
            feat[64 + j] = (val - mean[64 + j]) / std[64 + j];
        }
        // diff2 features (127..188)
        for (int j = 0; j < 62; j++) {
            float val = (float)xi[j + 2] - 2.0f * (float)xi[j + 1] + (float)xi[j];
            feat[127 + j] = (val - mean[127 + j]) / std[127 + j];
        }

        // linear score
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int f = 0; f < nfeat; f++) {
            float v = feat[f];
            const float *w = W + (long)f * C;
            for (int c = 0; c < C; c++) score[c] += v * w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```