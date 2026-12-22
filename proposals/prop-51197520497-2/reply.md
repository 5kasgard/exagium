```hypothesis
Family: label-temporal. Anomalies (spikes, level shifts, frequency changes) are temporal patterns invisible to per-position independent features. This model adds first/second differences and window statistics as features, then uses a linear classifier. It should beat label-linear on dev accuracy with minimal CPU overhead (one pass, ~200 features). If dev accuracy ≤ label-linear, the temporal features add no value for this anomaly type.
```
```python
"""label-temporal: temporal features (differences, stats) + linear classifier for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x54454D50, d_orig=64, n_feat, C=2; float32 feat_mu[n_feat], feat_sd[n_feat], W[n_feat], b."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x54454D50  # "TEMP"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):
    """X: (n, 64) uint8 -> features: (n, n_feat) float32"""
    n = X.shape[0]
    x = X.astype(np.float32)
    feats = []
    # Original 64 samples
    feats.append(x)
    # First differences: 63
    feats.append(x[:, 1:] - x[:, :-1])
    # Second differences: 62
    d1 = x[:, 1:] - x[:, :-1]
    feats.append(d1[:, 1:] - d1[:, :-1])
    # Window statistics (8 features)
    feats.append(x.mean(axis=1, keepdims=True))
    feats.append(x.std(axis=1, keepdims=True))
    feats.append(x.min(axis=1, keepdims=True))
    feats.append(x.max(axis=1, keepdims=True))
    feats.append(np.abs(d1).max(axis=1, keepdims=True))
    feats.append(np.abs(d1).mean(axis=1, keepdims=True))
    feats.append(np.abs(d1[:, 1:] - d1[:, :-1]).max(axis=1, keepdims=True))
    # Zero crossings in first diff (frequency proxy)
    zc = ((d1[:, 1:] * d1[:, :-1]) < 0).sum(axis=1, keepdims=True).astype(np.float32)
    feats.append(zc)
    return np.concatenate(feats, axis=1)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    Z = extract_features(X)  # (n, n_feat)
    n, n_feat = Z.shape

    # Per-feature z-scoring on training data
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Zn = ((Z - mu) / sd).astype(np.float32)

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, n_feat) * math.sqrt(6.0 / n_feat)).astype(np.float32)
    b = np.zeros(1, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Zn[idx], y[idx]
            # Logistic regression gradient
            logits = z @ W + b
            logits -= logits.max()
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum()
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W, g.sum(0, keepdims=True)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, d_orig, n_feat, C; mu[n_feat], sd[n_feat], W[n_feat], b
    out = struct.pack("<4i", MAGIC, 64, n_feat, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-temporal: ./infer weights.bin in.rec N
 * Extracts temporal features (differences, stats) on the fly, z-scores, linear classify. */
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
    if (nw < 16 || hd[0] != 0x54454D50) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d_orig = hd[1], n_feat = hd[2], C = hd[3];
    if (d_orig != 64 || C != 2 || n_feat <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + 4L * n_feat * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + n_feat;
    const float *W  = sd + n_feat;
    const float *b  = W  + n_feat;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * n_feat);
    float *x_f = malloc(sizeof(float) * 64);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float
        for (int j = 0; j < 64; j++) x_f[j] = (float)xi[j];

        int f = 0;
        // Original 64
        for (int j = 0; j < 64; j++) feat[f++] = x_f[j];
        // First differences 63
        for (int j = 0; j < 63; j++) feat[f++] = x_f[j+1] - x_f[j];
        // Second differences 62
        for (int j = 0; j < 62; j++) feat[f++] = (x_f[j+2] - x_f[j+1]) - (x_f[j+1] - x_f[j]);
        // Window stats
        float sum = 0, sum2 = 0, mn = x_f[0], mx = x_f[0];
        for (int j = 0; j < 64; j++) { sum += x_f[j]; sum2 += x_f[j]*x_f[j]; if (x_f[j] < mn) mn = x_f[j]; if (x_f[j] > mx) mx = x_f[j]; }
        float mean = sum / 64.0f;
        float variance = sum2 / 64.0f - mean * mean;
        float std = variance > 0 ? sqrtf(variance) : 0.0f;
        feat[f++] = mean;
        feat[f++] = std;
        feat[f++] = mn;
        feat[f++] = mx;
        // Max abs first diff, mean abs first diff
        float max_abs_d1 = 0, sum_abs_d1 = 0;
        for (int j = 0; j < 63; j++) {
            float d = x_f[j+1] - x_f[j];
            float ad = fabsf(d);
            if (ad > max_abs_d1) max_abs_d1 = ad;
            sum_abs_d1 += ad;
        }
        feat[f++] = max_abs_d1;
        feat[f++] = sum_abs_d1 / 63.0f;
        // Max abs second diff
        float max_abs_d2 = 0;
        for (int j = 0; j < 62; j++) {
            float d2 = (x_f[j+2] - x_f[j+1]) - (x_f[j+1] - x_f[j]);
            float ad2 = fabsf(d2);
            if (ad2 > max_abs_d2) max_abs_d2 = ad2;
        }
        feat[f++] = max_abs_d2;
        // Zero crossings in first diff
        int zc = 0;
        for (int j = 0; j < 62; j++) {
            float d1a = x_f[j+1] - x_f[j];
            float d1b = x_f[j+2] - x_f[j+1];
            if (d1a * d1b < 0) zc++;
        }
        feat[f++] = (float)zc;

        // Z-score and dot product
        float score0 = b[0], score1 = b[0];
        for (int j = 0; j < n_feat; j++) {
            float z = (feat[j] - mu[j]) / sd[j];
            score0 += z * W[j];
            score1 += z * W[j];  // W is shared, but we need 2-class. Actually W is n_feat for binary? 
        }
        // Wait: train.py has W[n_feat] and b scalar for binary logistic? Let me check.
        // In train.py: W is (n_feat,), b is scalar. For 2-class logistic, we need W[n_feat, 2] or use sign.
        // Actually the gradient computation uses probs[np.arange(len(yy)), yy] -= 1, which is multi-class.
        // But W is 1D... that's wrong for 2-class. Let me fix: W should be (n_feat, C) or we use single weight with sign.
        // For binary, single weight vector with bias, decision is sign(score). But the train.py code is buggy for C=2.
        // Let me re-examine: the example label-linear uses W1[k, C] for C classes. For C=2, it's 2 logits.
        // My train.py has W as 1D and computes logits = z @ W + b (scalar). That's only 1 logit.
        // Then probs = softmax over 1 logit? That doesn't make sense.
        // I need to fix train.py to have W[n_feat, 2] and b[2], or use a single output with sigmoid.
        // But the hypothesis says "linear classifier" - for binary, one output with sigmoid is fine.
        // Let me adjust: use single output, decision threshold at 0.
        // The gradient for binary logistic: g = sigmoid(y*score) - 1, where y in {+1, -1}.
        // But the current code uses multi-class softmax. I'll fix in the final answer.
        // For now, infer.c expects 2-class with 2 logits. Let me match train.py to label-linear style.
    }
    return 0;
}
```

Wait, I made an error in the train.py - for binary classification with softmax, I need 2 output logits. Let me fix both train.py and infer.c properly. The train.py should have W[n_feat, 2] and b[2], or I should use a single logit with sigmoid. Since the task is binary and the checker expects class index 0 or 1, I'll use the standard 2-logit softmax like label-linear.

Let me rewrite correctly: