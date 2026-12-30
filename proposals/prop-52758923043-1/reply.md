```hypothesis
We propose a feature-based logistic regression family "anomfeat" that computes 9 handcrafted features per 64-byte window (mean, std, max, min, high/low spike counts, zero-crossing rate, lag-1 autocorrelation, and variance of first differences). These features directly target the three anomaly types: spike (spike counts), level shift (mean, max/min), and frequency change (zero-crossings, autocorrelation, diff variance). A regularized logistic regression on these normalized features should be more accurate than the per-byte linear model while being extremely fast and tiny at inference. If dev accuracy does not exceed label-linear (0.9695), the features are insufficient or the linear model on raw bytes is already optimal for this task.
```
```python
"""anomfeat: handcrafted features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 200
MAGIC = 0x414E4F46  # "ANOF"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, 9), dtype=np.float32)
    xf = X.astype(np.float32)
    mean = xf.mean(axis=1)
    std = xf.std(axis=1) + 1e-8
    f[:, 0] = mean
    f[:, 1] = std
    f[:, 2] = xf.max(axis=1)
    f[:, 3] = xf.min(axis=1)
    # spike counts
    high_thresh = mean + 3 * std
    low_thresh = mean - 3 * std
    f[:, 4] = np.sum(xf > high_thresh[:, None], axis=1)
    f[:, 5] = np.sum(xf < low_thresh[:, None], axis=1)
    # zero-crossing rate of centered signal
    centered = xf - mean[:, None]
    prod = centered[:, :-1] * centered[:, 1:]
    f[:, 6] = np.sum(prod < 0, axis=1).astype(np.float32)
    # lag-1 autocorrelation
    num = np.sum(centered[:, :-1] * centered[:, 1:], axis=1)
    den = np.sum(centered * centered, axis=1) + 1e-8
    f[:, 7] = num / den
    # variance of first differences
    diff = xf[:, 1:] - xf[:, :-1]
    f[:, 8] = diff.var(axis=1)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    C = card["classes"]
    assert C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # compute features
    F = compute_features(X_bytes)
    n, k = F.shape
    # z-score features
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0) + 1e-8
    Z = (F - f_mean) / f_std

    # logistic regression (binary)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, k) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(1, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def sigmoid_grad(scores, y):
        # scores: (batch,), y: (batch,)
        p = 1.0 / (1.0 + np.exp(-scores))
        g = p - y
        return g.astype(np.float32)

    for _ in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            scores = z @ W + b
            g = sigmoid_grad(scores, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum()
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<2i", MAGIC, k)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* anomfeat inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: one byte class (0 or 1). */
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
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    int k = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    if (magic != 0x414E4F46 || k != 9) { fprintf(stderr, "bad weights header\n"); return 3; }
    int expected = 8 + 4 * k * 2 + 4 * k + 4; // magic, k, f_mean[k], f_std[k], W[k], b
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %d\n", nw, expected); return 3; }

    const float *f_mean = (const float *)(wb + 8);
    const float *f_std = f_mean + k;
    const float *W = f_std + k;
    const float *b = W + k;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[9];
    for (long i = 0; i < N; i++) {
        uint32_t rec_len; const unsigned char *xi = next_rec(x, nx, &pos, &rec_len);
        if (rec_len != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, rec_len); return 3; }

        // compute features
        float sum = 0.0f, sum2 = 0.0f;
        float maxv = -1e9f, minv = 1e9f;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            sum += v;
            sum2 += v * v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        float mean = sum / 64.0f;
        float variance = sum2 / 64.0f - mean * mean;
        float std = sqrtf(variance > 0 ? variance : 1e-8f);

        int spike_high = 0, spike_low = 0;
        float high_thresh = mean + 3.0f * std;
        float low_thresh = mean - 3.0f * std;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            if (v > high_thresh) spike_high++;
            if (v < low_thresh) spike_low++;
        }

        int zero_cross = 0;
        float autocorr_num = 0.0f, autocorr_den = 0.0f;
        float diff_var_sum = 0.0f, diff_var_sum2 = 0.0f;
        for (int j = 0; j < 63; j++) {
            float c0 = (float)xi[j] - mean;
            float c1 = (float)xi[j+1] - mean;
            if (c0 * c1 < 0) zero_cross++;
            autocorr_num += c0 * c1;
            autocorr_den += c0 * c0;
            float diff = (float)xi[j+1] - (float)xi[j];
            diff_var_sum += diff;
            diff_var_sum2 += diff * diff;
        }
        autocorr_den += ((float)xi[63] - mean) * ((float)xi[63] - mean);
        float autocorr = autocorr_num / (autocorr_den + 1e-8f);
        float diff_mean = diff_var_sum / 63.0f;
        float diff_var = diff_var_sum2 / 63.0f - diff_mean * diff_mean;

        feat[0] = mean; feat[1] = std; feat[2] = maxv; feat[3] = minv;
        feat[4] = (float)spike_high; feat[5] = (float)spike_low;
        feat[6] = (float)zero_cross; feat[7] = autocorr; feat[8] = diff_var;

        // normalize
        for (int j = 0; j < 9; j++) feat[j] = (feat[j] - f_mean[j]) / f_std[j];

        // linear score
        float score = b[0];
        for (int j = 0; j < 9; j++) score += feat[j] * W[j];

        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```