```hypothesis
Family: anomlog (logistic regression on handcrafted anomaly features). The 64-byte windows are quantized sinusoids; anomalies are spikes, level shifts, or frequency changes. A small set of statistical features (mean, std, range, first-difference stats, autocorrelation, zero-crossings, half-window mean difference) captures these distortions well. A linear model on these features should be highly accurate, extremely fast at inference (only ~8 features), and deterministic. If dev accuracy is below 0.97, the feature set is insufficient.
```
```python
"""anomlog: logistic regression on handcrafted features for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # "ANOM"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8 -> (n, 8) float32
    n = X.shape[0]
    f = np.zeros((n, 8), dtype=np.float32)
    x = X.astype(np.float32)  # 0..255
    # 0: mean
    f[:,0] = x.mean(axis=1)
    # 1: std
    f[:,1] = x.std(axis=1)
    # 2: max - min
    f[:,2] = x.max(axis=1) - x.min(axis=1)
    # first differences
    diff = x[:,1:] - x[:,:-1]  # (n, 63)
    abs_diff = np.abs(diff)
    # 3: mean absolute first difference
    f[:,3] = abs_diff.mean(axis=1)
    # 4: max absolute first difference
    f[:,4] = abs_diff.max(axis=1)
    # 5: autocorrelation at lag 1
    x1 = x[:,:-1]; x2 = x[:,1:]
    num = (x1 * x2).sum(axis=1)
    den = (x1 * x1).sum(axis=1) + 1e-8
    f[:,5] = num / den
    # 6: zero crossings of first differences (sign changes)
    sign = np.sign(diff)
    # ignore zeros? treat zero as positive? we'll treat zero as no crossing.
    # crossing when sign[i] * sign[i-1] < 0
    cross = (sign[:,1:] * sign[:,:-1] < 0).sum(axis=1)
    f[:,6] = cross.astype(np.float32)
    # 7: mean first half - mean second half
    half = 32
    f[:,7] = x[:,:half].mean(axis=1) - x[:,half:].mean(axis=1)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    rng = np.random.default_rng(SEED)

    # Compute features
    F = 8
    feat = compute_features(X)  # (n, F) float32
    # Standardize features on training data
    mean = feat.mean(axis=0).astype(np.float32)
    std = feat.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    feat_norm = (feat - mean) / std  # (n, F)

    n, k = feat_norm.shape
    # Linear model: weights (F, C), bias (C)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, y_idx):
        # logits: (batch, C)
        max_log = logits.max(axis=1, keepdims=True)
        exp_log = np.exp(logits - max_log)
        probs = exp_log / exp_log.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return probs / len(y_idx)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = feat_norm[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)  # (batch, C)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, F, mean[F], std[F], W[F][C], b[C]
    out = struct.pack("<2i", MAGIC, F)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()  # row-major: F x C
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* anomlog inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1). */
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
    // x: 64 bytes, feat: 8 floats
    float sum = 0.0f, sum_sq = 0.0f;
    float min_v = 255.0f, max_v = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        sum += v;
        sum_sq += v * v;
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
    }
    float mean = sum / 64.0f;
    float variance = sum_sq / 64.0f - mean * mean;
    if (variance < 0) variance = 0;
    float std = sqrtf(variance);

    feat[0] = mean;
    feat[1] = std;
    feat[2] = max_v - min_v;

    // first differences
    float sum_abs_diff = 0.0f;
    float max_abs_diff = 0.0f;
    float diff[63];
    for (int i = 0; i < 63; i++) {
        float d = (float)x[i+1] - (float)x[i];
        diff[i] = d;
        float ad = fabsf(d);
        sum_abs_diff += ad;
        if (ad > max_abs_diff) max_abs_diff = ad;
    }
    feat[3] = sum_abs_diff / 63.0f;
    feat[4] = max_abs_diff;

    // autocorrelation lag 1
    float num = 0.0f, den = 0.0f;
    for (int i = 0; i < 63; i++) {
        float v1 = (float)x[i];
        float v2 = (float)x[i+1];
        num += v1 * v2;
        den += v1 * v1;
    }
    feat[5] = (den > 1e-8f) ? num / den : 0.0f;

    // zero crossings of first differences
    int crossings = 0;
    for (int i = 1; i < 63; i++) {
        if (diff[i] * diff[i-1] < 0.0f) crossings++;
    }
    feat[6] = (float)crossings;

    // mean first half - mean second half
    float sum_first = 0.0f, sum_second = 0.0f;
    for (int i = 0; i < 32; i++) sum_first += (float)x[i];
    for (int i = 32; i < 64; i++) sum_second += (float)x[i];
    feat[7] = sum_first / 32.0f - sum_second / 32.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1];
    if (F != 8) { fprintf(stderr, "unexpected feature count %d\n", F); return 3; }
    // layout: magic(4), F(4), mean[F], std[F], W[F*2], b[2]
    float *mean = (float *)(hd + 2);
    float *std = mean + F;
    float *W = std + F;
    float *b = W + F * 2;
    long expected = 16 + 4L * (F + F + F * 2 + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[8], norm_feat[8], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < F; j++) {
            norm_feat[j] = (feat[j] - mean[j]) / std[j];
        }
        scores[0] = b[0]; scores[1] = b[1];
        for (int j = 0; j < F; j++) {
            scores[0] += norm_feat[j] * W[j * 2 + 0];
            scores[1] += norm_feat[j] * W[j * 2 + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```