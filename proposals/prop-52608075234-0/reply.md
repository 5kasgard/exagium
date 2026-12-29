```hypothesis
Family: label-diff-linear. Logistic regression on raw bytes plus first and second differences (64+63+62=189 features), each z-scored per feature position. Anomalies manifest as large deviations in differences: spikes give isolated large 1st differences, level shifts give sustained 1st differences, frequency changes alter 2nd difference patterns. This adds temporal context that per-position linear model misses. If dev accuracy does not exceed label-linear, the per-position statistics already capture the anomalies or difference noise dominates.
```
```python
"""label-diff-linear: linear model on raw + 1st/2nd differences for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic(0x4449464C), d, nfeat, C; float32 mean[nfeat], std[nfeat], W[nfeat*C], b[C]."""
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


def compute_features(X):
    """X: (n, 64) uint8 -> (n, 189) float32 features: raw, diff1, diff2."""
    n, d = X.shape
    assert d == 64
    Xf = X.astype(np.float32)
    feats = [Xf]
    # first differences: 63
    diff1 = Xf[:, 1:] - Xf[:, :-1]
    feats.append(diff1)
    # second differences: 62
    diff2 = diff1[:, 1:] - diff1[:, :-1]
    feats.append(diff2)
    return np.concatenate(feats, axis=1).astype(np.float32)  # (n, 189)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Compute features
    Z = compute_features(X_bytes)  # (n, 189)
    n, nfeat = Z.shape
    assert nfeat == 189

    # Z-score per feature using training data
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd  # (n, nfeat)

    rng = np.random.default_rng(SEED)
    # Logistic regression weights
    W = (rng.uniform(-1, 1, (nfeat, C)) * math.sqrt(6.0 / nfeat)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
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
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights: magic, d, nfeat, C; mean, std, W, b (all float32 little-endian)
    magic = 0x4449464C  # "LFID" little-endian
    out = struct.pack("<4i", magic, X_bytes.shape[1], nfeat, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-diff-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Features: raw[64], diff1[63], diff2[62] = 189.
 * Weights: magic 0x4449464C, d, nfeat, C; float32 mean[nfeat], std[nfeat], W[nfeat*C], b[C].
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
    if (nw < 16 || hd[0] != 0x4449464C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], nfeat = hd[2], C = hd[3];
    if (d != 64 || nfeat != 189 || C != 2) { fprintf(stderr, "unexpected dims: d=%d nfeat=%d C=%d\n", d, nfeat, C); return 3; }
    long expected = 16L + 4L * (2L * nfeat + (long)nfeat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + nfeat;
    const float *W = std + nfeat;
    const float *b = W + (long)nfeat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * nfeat);
    float *score = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* raw features */
        for (int j = 0; j < 64; j++) feat[j] = (float)xi[j];
        /* first differences */
        for (int j = 0; j < 63; j++) feat[64 + j] = (float)xi[j + 1] - (float)xi[j];
        /* second differences */
        for (int j = 0; j < 62; j++) feat[127 + j] = feat[65 + j] - feat[64 + j]; /* diff1[j+1]-diff1[j] */

        /* z-score and compute scores */
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int f = 0; f < nfeat; f++) {
            float z = (feat[f] - mean[f]) / std[f];
            for (int c = 0; c < C; c++) score[c] += z * W[(long)f * C + c];
        }

        unsigned char best = 0;
        if (score[1] > score[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```