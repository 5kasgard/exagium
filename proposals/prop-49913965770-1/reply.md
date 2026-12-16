```hypothesis
Family: label-temporal. The anomaly types (spike, level shift, frequency change) manifest as distinct temporal patterns. Hand-crafted time-domain features (mean, std, max diff, autocorrelations, zero-crossings) capture these efficiently. A linear model on 8 normalized features should outperform per-byte logistic regression because it aggregates information across the 64-sample window, reducing noise sensitivity. If dev accuracy does not exceed label-linear by >0.5%, the feature set is insufficient.
```

```python
"""label-temporal: temporal features + linear classifier for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weight format: magic 0x54424C32, d=8, H=0, C=2; float32 feature_mean[8], feature_std[8], W[8][2], b[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54424C32
D_FEAT = 8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def bytes_to_float(arr):
    # quantized as (x+4)/8*255 rounded -> x = (byte/255)*8 - 4
    return (arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def compute_features(X_float):
    # X_float: (n, 64)
    n = X_float.shape[0]
    feats = np.zeros((n, D_FEAT), dtype=np.float32)
    for i in range(n):
        x = X_float[i]
        # 1. mean
        feats[i, 0] = x.mean()
        # 2. std
        feats[i, 1] = x.std()
        # 3. max absolute value
        feats[i, 2] = np.max(np.abs(x))
        # 4. max absolute difference between consecutive samples
        diff = np.diff(x)
        feats[i, 3] = np.max(np.abs(diff)) if diff.size else 0.0
        # 5. autocorrelation at lag 1
        if n > 1:
            x1 = x[:-1]; x2 = x[1:]
            feats[i, 4] = np.corrcoef(x1, x2)[0, 1] if x1.std() > 0 and x2.std() > 0 else 0.0
        # 6. autocorrelation at lag 2
        if n > 2:
            x1 = x[:-2]; x2 = x[2:]
            feats[i, 5] = np.corrcoef(x1, x2)[0, 1] if x1.std() > 0 and x2.std() > 0 else 0.0
        # 7. high-frequency energy (sum of squared differences)
        feats[i, 6] = np.sum(diff * diff)
        # 8. zero-crossing rate (crossings of mean)
        crossings = np.sum((x[:-1] - feats[i, 0]) * (x[1:] - feats[i, 0]) < 0)
        feats[i, 7] = crossings / 63.0
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    X_float = bytes_to_float(X_bytes)
    Z = compute_features(X_float)

    # normalize features on training set
    f_mean = Z.mean(axis=0)
    f_std = Z.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z_norm = (Z - f_mean) / f_std

    n, d = Z_norm.shape
    assert d == D_FEAT

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_norm[idx], y[idx]
            scores = z @ W + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    # header: magic, d, H, C
    header = struct.pack("<4i", MAGIC, D_FEAT, 0, C)
    # feature mean, std
    feat_bytes = f_mean.astype("<f4").tobytes() + f_std.astype("<f4").tobytes()
    # model weights
    model_bytes = W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + feat_bytes + model_bytes)

if __name__ == "__main__":
    main()
```

```c
/* label-temporal infer: ./infer weights.bin in.rec N
 * Reads 64-byte records, computes 8 temporal features, normalizes, linear classification. */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x54424C32) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 8 || H != 0 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + (long)d * 4 * 2 + (long)d * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *f_mean = (const float *)(hd + 4);
    const float *f_std = f_mean + d;
    const float *W = f_std + d;
    const float *b = W + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert to float: (byte/255)*8 - 4
        float samp[64];
        for (int j = 0; j < 64; j++) samp[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        // feature 0: mean
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += samp[j];
        feat[0] = sum / 64.0f;

        // feature 1: std
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = samp[j] - feat[0]; var += d * d; }
        feat[1] = sqrtf(var / 64.0f);

        // feature 2: max absolute value
        float maxabs = 0.0f;
        for (int j = 0; j < 64; j++) { float a = fabsf(samp[j]); if (a > maxabs) maxabs = a; }
        feat[2] = maxabs;

        // feature 3: max absolute diff
        float maxdiff = 0.0f;
        for (int j = 0; j < 63; j++) { float a = fabsf(samp[j+1] - samp[j]); if (a > maxdiff) maxdiff = a; }
        feat[3] = maxdiff;

        // feature 4: autocorr lag 1
        float num = 0.0f, den1 = 0.0f, den2 = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d1 = samp[j] - feat[0];
            float d2 = samp[j+1] - feat[0];
            num += d1 * d2;
            den1 += d1 * d1;
            den2 += d2 * d2;
        }
        feat[4] = (den1 > 0 && den2 > 0) ? num / sqrtf(den1 * den2) : 0.0f;

        // feature 5: autocorr lag 2
        num = den1 = den2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d1 = samp[j] - feat[0];
            float d2 = samp[j+2] - feat[0];
            num += d1 * d2;
            den1 += d1 * d1;
            den2 += d2 * d2;
        }
        feat[5] = (den1 > 0 && den2 > 0) ? num / sqrtf(den1 * den2) : 0.0f;

        // feature 6: high-freq energy (sum of squared diffs)
        float hf = 0.0f;
        for (int j = 0; j < 63; j++) { float d = samp[j+1] - samp[j]; hf += d * d; }
        feat[6] = hf;

        // feature 7: zero-crossing rate (crossings of mean)
        int crossings = 0;
        for (int j = 0; j < 63; j++) {
            if ((samp[j] - feat[0]) * (samp[j+1] - feat[0]) < 0) crossings++;
        }
        feat[7] = crossings / 63.0f;

        // normalize
        for (int j = 0; j < 8; j++) feat[j] = (feat[j] - f_mean[j]) / f_std[j];

        // linear classification
        for (int c = 0; c < 2; c++) {
            float s = b[c];
            for (int j = 0; j < 8; j++) s += feat[j] * W[(long)j * 2 + c];
            scores[c] = s;
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```