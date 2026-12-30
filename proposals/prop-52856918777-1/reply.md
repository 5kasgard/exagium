```hypothesis
Family: label-tsfeat (time-series feature extractor + logistic regression).
Why: The anomalies (spike, level shift, frequency change) manifest as distinct statistical patterns in the 64-sample window. A small set of handcrafted features (mean, std, max diff, zero-crossings, etc.) captures these patterns more efficiently than per-byte linear weights, yielding higher accuracy with far fewer parameters and lower inference cost.
Failure signal: If dev accuracy does not exceed label-linear, the per-byte linear model already captures the relevant patterns or the handcrafted features are insufficient.
```

```python
"""label-tsfeat: fixed time-series feature extractor (10 stats) + multinomial logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights format: magic 0x54534631, n_feat (10), n_class (2), float32 mean[10], std[10], W[10][2], b[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54534631  # 'TSF1'
N_FEAT = 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 10) float32 features."""
    n = X_bytes.shape[0]
    X = X_bytes.astype(np.float32)
    feats = np.zeros((n, N_FEAT), dtype=np.float32)
    # 0: mean
    feats[:, 0] = X.mean(axis=1)
    # 1: std
    feats[:, 1] = X.std(axis=1)
    # 2: max
    feats[:, 2] = X.max(axis=1)
    # 3: min
    feats[:, 3] = X.min(axis=1)
    # 4: max absolute first difference
    diff1 = np.abs(X[:, 1:] - X[:, :-1])
    feats[:, 4] = diff1.max(axis=1)
    # 5: max absolute second difference
    diff2 = np.abs(X[:, 2:] - 2 * X[:, 1:-1] + X[:, :-2])
    feats[:, 5] = diff2.max(axis=1)
    # 6: zero crossings of first difference
    d1 = X[:, 1:] - X[:, :-1]
    sign_changes = ((d1[:, 1:] * d1[:, :-1]) < 0).sum(axis=1)
    feats[:, 6] = sign_changes.astype(np.float32)
    # 7: mean first half - mean second half
    feats[:, 7] = X[:, :32].mean(axis=1) - X[:, 32:].mean(axis=1)
    # 8: sum of squared first differences (energy)
    feats[:, 8] = (diff1 ** 2).sum(axis=1)
    # 9: max - min (range)
    feats[:, 9] = feats[:, 2] - feats[:, 3]
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Feature extraction
    Z = extract_features(X_bytes)  # (n, 10)
    n, d = Z.shape
    assert d == N_FEAT

    # Standardize features using training statistics
    mean = Z.mean(axis=0)
    std = Z.std(axis=0)
    std[std == 0] = 1.0
    Z = (Z - mean) / std

    # Logistic regression with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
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
            scores = z @ W + b
            g = softmax_grad(scores, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, n_feat, n_class, mean[10], std[10], W[10][2], b[2]
    header = struct.pack("<3i", MAGIC, N_FEAT, C)
    body = mean.astype("<f4").tobytes() + std.astype("<f4").tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-tsfeat inference: ./infer weights.bin in.rec N
 * Computes 10 time-series features per 64-byte window, standardizes, linear score, argmax. */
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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x54534631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], n_class = hd[2];
    if (n_feat != 10 || n_class != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + (long)n_feat * 2 * 4 + (long)n_feat * n_class * 4 + (long)n_class * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 3);
    const float *std  = mean + n_feat;
    const float *W    = std + n_feat;
    const float *b    = W + (long)n_feat * n_class;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // 0: mean
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xf[j];
        feat[0] = sum / 64.0f;

        // 1: std
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - feat[0]; var += d * d; }
        feat[1] = sqrtf(var / 64.0f);

        // 2: max, 3: min
        float mx = xf[0], mn = xf[0];
        for (int j = 1; j < 64; j++) {
            if (xf[j] > mx) mx = xf[j];
            if (xf[j] < mn) mn = xf[j];
        }
        feat[2] = mx; feat[3] = mn;

        // 4: max abs first diff, 8: sum sq first diff
        float max_diff1 = 0.0f, sum_sq_diff1 = 0.0f;
        for (int j = 1; j < 64; j++) {
            float d = fabsf(xf[j] - xf[j-1]);
            if (d > max_diff1) max_diff1 = d;
            sum_sq_diff1 += d * d;
        }
        feat[4] = max_diff1; feat[8] = sum_sq_diff1;

        // 5: max abs second diff
        float max_diff2 = 0.0f;
        for (int j = 2; j < 64; j++) {
            float d = fabsf(xf[j] - 2.0f * xf[j-1] + xf[j-2]);
            if (d > max_diff2) max_diff2 = d;
        }
        feat[5] = max_diff2;

        // 6: zero crossings of first diff
        int zc = 0;
        float prev_diff = xf[1] - xf[0];
        for (int j = 2; j < 64; j++) {
            float diff = xf[j] - xf[j-1];
            if (prev_diff * diff < 0.0f) zc++;
            prev_diff = diff;
        }
        feat[6] = (float)zc;

        // 7: mean first half - mean second half
        float sum1 = 0.0f, sum2 = 0.0f;
        for (int j = 0; j < 32; j++) sum1 += xf[j];
        for (int j = 32; j < 64; j++) sum2 += xf[j];
        feat[7] = sum1/32.0f - sum2/32.0f;

        // 9: range
        feat[9] = mx - mn;

        // Standardize and compute scores
        for (int c = 0; c < 2; c++) score[c] = b[c];
        for (int f = 0; f < 10; f++) {
            float z = (feat[f] - mean[f]) / std[f];
            for (int c = 0; c < 2; c++) score[c] += z * W[(long)f * 2 + c];
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```