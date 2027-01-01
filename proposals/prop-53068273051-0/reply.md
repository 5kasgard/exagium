```hypothesis
Family: label-diff — logistic regression on per-position values, 1st/2nd differences, and global mean/std (194 features).
Why: Anomalies in quantized noisy sinusoids (spikes ±8σ, level shifts +6σ, frequency changes) manifest as outliers in derivatives; diff features make them linearly separable with minimal compute.
Failure: If dev accuracy ≤ label-linear baseline, the quantization/noise obscures derivative signals or linear separation is insufficient.
```
```python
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
    """X: (n, 64) uint8 -> (n, 194) float32 features"""
    n, d = X.shape
    assert d == 64
    Xf = X.astype(np.float32)
    feats = np.zeros((n, 194), dtype=np.float32)
    # 0-63: values
    feats[:, :64] = Xf
    # 64-127: first differences (diff[0]=0)
    feats[:, 64] = 0
    feats[:, 65:128] = Xf[:, 1:] - Xf[:, :63]
    # 128-191: second differences (diff2[0]=diff2[1]=0)
    feats[:, 128] = 0
    feats[:, 129] = 0
    feats[:, 130:192] = Xf[:, 2:] - 2 * Xf[:, 1:63] + Xf[:, :62]
    # 192-193: global mean, std
    feats[:, 192] = Xf.mean(axis=1)
    feats[:, 193] = Xf.std(axis=1)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    Z = compute_features(X_bytes)  # (n, 194)
    n, k = Z.shape
    assert k == 194

    rng = np.random.default_rng(SEED)
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd
    Z = Z.astype(np.float32)

    W = np.zeros((k, C), np.float32)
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
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export: magic 0x44494646 ("DIFF"), d, nfeat, C, mu[nfeat], sd[nfeat], W[nfeat,C], b[C]
    out = struct.pack("<4i", 0x44494646, X_bytes.shape[1], k, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 16 || hd[0] != 0x44494646) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], nfeat = hd[2], C = hd[3];
    if (d != 64 || nfeat != 194 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (2L * nfeat + (long)nfeat * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + nfeat;
    const float *W = sd + nfeat;
    const float *b = W + (long)nfeat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * nfeat);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        for (int j = 0; j < 64; j++) feat[j] = xf[j];
        feat[64] = 0.0f;
        for (int j = 1; j < 64; j++) feat[64 + j] = xf[j] - xf[j - 1];
        feat[128] = 0.0f;
        feat[129] = 0.0f;
        for (int j = 2; j < 64; j++) feat[130 + j - 2] = xf[j] - 2.0f * xf[j - 1] + xf[j - 2];

        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xf[j];
        float mean = sum / 64.0f;
        feat[192] = mean;
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float diff = xf[j] - mean; var += diff * diff; }
        feat[193] = sqrtf(var / 64.0f);

        for (int j = 0; j < nfeat; j++) feat[j] = (feat[j] - mu[j]) / sd[j];

        for (int c = 0; c < C; c++) logits[c] = b[c];
        for (int j = 0; j < nfeat; j++) {
            float f = feat[j];
            for (int c = 0; c < C; c++) logits[c] += f * W[(long)j * C + c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```