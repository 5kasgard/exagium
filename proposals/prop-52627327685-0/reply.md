```hypothesis
Family: label-tsfeat. Extract 10 statistical features per 64-sample window (mean, std, min, max, first-difference mean/std/max/min, second-difference mean/std) and train a logistic regression. Anomalies (spike, level shift, frequency change) manifest as global statistical deviations that per-byte linear models miss. If dev accuracy does not beat label-linear, the feature set is insufficient for this task.
```

```python
"""label-tsfeat: time-series feature extraction + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 10  # mean, std, min, max, diff_mean, diff_std, diff_max, diff_min, diff2_mean, diff2_std
MAGIC = 0x54534631  # "TSF1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8 -> (n, N_FEAT) float32
    n = X.shape[0]
    f = np.zeros((n, N_FEAT), dtype=np.float32)
    x = X.astype(np.float32)
    # basic stats
    f[:, 0] = x.mean(axis=1)
    f[:, 1] = x.std(axis=1)
    f[:, 2] = x.min(axis=1)
    f[:, 3] = x.max(axis=1)
    # first differences
    diff = x[:, 1:] - x[:, :-1]  # (n, 63)
    f[:, 4] = diff.mean(axis=1)
    f[:, 5] = diff.std(axis=1)
    f[:, 6] = diff.max(axis=1)
    f[:, 7] = diff.min(axis=1)
    # second differences
    diff2 = diff[:, 1:] - diff[:, :-1]  # (n, 62)
    f[:, 8] = diff2.mean(axis=1)
    f[:, 9] = diff2.std(axis=1)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)
    # feature extraction
    Z = extract_features(X)  # (n, N_FEAT)
    # standardize features
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (Z - feat_mean) / feat_std

    n, k = Z.shape
    assert k == N_FEAT

    # logistic regression weights
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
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

    # pack weights: magic, N_FEAT, C, feat_mean, feat_std, W, b
    out = struct.pack("<3i", MAGIC, N_FEAT, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-tsfeat inference: ./infer weights.bin in.rec N */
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

static void compute_features(const unsigned char *x, float *feat) {
    float sum = 0.0f, sum_sq = 0.0f;
    float minv = 255.0f, maxv = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        sum += v; sum_sq += v * v;
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
    }
    float mean = sum / 64.0f;
    float std = sqrtf(fmaxf(0.0f, sum_sq / 64.0f - mean * mean));
    feat[0] = mean; feat[1] = std; feat[2] = minv; feat[3] = maxv;

    // first differences
    float diff[63];
    float diff_sum = 0.0f, diff_sq = 0.0f;
    float diff_min = 255.0f, diff_max = -255.0f;
    for (int i = 0; i < 63; i++) {
        float d = (float)x[i + 1] - (float)x[i];
        diff[i] = d;
        diff_sum += d; diff_sq += d * d;
        if (d < diff_min) diff_min = d;
        if (d > diff_max) diff_max = d;
    }
    float diff_mean = diff_sum / 63.0f;
    float diff_std = sqrtf(fmaxf(0.0f, diff_sq / 63.0f - diff_mean * diff_mean));
    feat[4] = diff_mean; feat[5] = diff_std; feat[6] = diff_max; feat[7] = diff_min;

    // second differences
    float diff2_sum = 0.0f, diff2_sq = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d2 = diff[i + 1] - diff[i];
        diff2_sum += d2; diff2_sq += d2 * d2;
    }
    float diff2_mean = diff2_sum / 62.0f;
    float diff2_std = sqrtf(fmaxf(0.0f, diff2_sq / 62.0f - diff2_mean * diff2_mean));
    feat[8] = diff2_mean; feat[9] = diff2_std;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x54534631) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_feat = (int)hd[1], C = (int)hd[2];
    if (n_feat != 10 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + (long)n_feat * 2 * 4 + (long)C * n_feat * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std = feat_mean + n_feat;
    const float *W = feat_std + n_feat;
    const float *b = W + (long)C * n_feat;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], z[10], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < n_feat; j++) {
            float s = feat_std[j];
            z[j] = (feat[j] - feat_mean[j]) / (s != 0.0f ? s : 1.0f);
        }
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < n_feat; j++) sum += z[j] * W[(long)c * n_feat + j];
            logits[c] = sum;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```