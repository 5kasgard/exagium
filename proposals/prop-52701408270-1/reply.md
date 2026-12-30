```hypothesis
The anomaly windows are 64-sample quantized sinusoids; anomalies (spike, level shift, frequency change) manifest as distinct statistical deviations (sudden large differences, mean shifts, altered autocorrelation). A linear model on a small set of handcrafted time-series statistics (mean, variance, range, consecutive differences, half-window means, autocorrelation) captures these deviations with far fewer parameters than per-byte tables, yielding higher accuracy at lower inference cost.
```

```python
"""stat-linear: linear model on handcrafted time-series statistics for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Features: mean, variance, min, max, range, sum_abs_diff, max_abs_diff,
diff_means (first half - second half), autocorr_lag1, sum_sq_diff.
Exported as float32: magic 0x53544C31, d, H=0, C; means[d], stds[d], W[d*C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544C31  # "STL1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, 10), dtype=np.float32)
    x = X.astype(np.float32)
    # 1: mean
    f[:, 0] = x.mean(axis=1)
    # 2: variance
    f[:, 1] = x.var(axis=1)
    # 3: min
    f[:, 2] = x.min(axis=1)
    # 4: max
    f[:, 3] = x.max(axis=1)
    # 5: range
    f[:, 4] = f[:, 3] - f[:, 2]
    # 6: sum of absolute differences
    diff = np.abs(x[:, 1:] - x[:, :-1])
    f[:, 5] = diff.sum(axis=1)
    # 7: max absolute difference
    f[:, 6] = diff.max(axis=1)
    # 8: diff_means (first half - second half)
    f[:, 7] = x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1)
    # 9: autocorr_lag1 (mean of x[i]*x[i+1])
    f[:, 8] = (x[:, :-1] * x[:, 1:]).mean(axis=1)
    # 10: sum of squared differences
    f[:, 9] = (diff ** 2).sum(axis=1)
    return f

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    F = compute_features(X)  # (n, d)
    n, d = F.shape

    # Normalize features
    means = F.mean(axis=0)
    stds = F.std(axis=0)
    stds[stds == 0] = 1.0
    Z = (F - means) / stds  # (n, d)

    # Linear model (logistic regression)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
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
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights
    out = struct.pack("<4i", MAGIC, d, 0, C)
    out += means.astype("<f4").tobytes()
    out += stds.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* stat-linear inference: ./infer weights.bin in.rec N
 * Computes 10 handcrafted statistics per 64-byte window, normalizes, linear classification. */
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
    float min_v = 255.0f, max_v = 0.0f;
    float sum_abs_diff = 0.0f, max_abs_diff = 0.0f, sum_sq_diff = 0.0f;
    float sum_first = 0.0f, sum_second = 0.0f;
    float autocorr = 0.0f;

    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        sum += v;
        sum_sq += v * v;
        if (v < min_v) min_v = v;
        if (v > max_v) max_v = v;
        if (i < 32) sum_first += v; else sum_second += v;
    }
    feat[0] = sum / 64.0f;                     // mean
    feat[1] = sum_sq / 64.0f - feat[0]*feat[0]; // variance
    feat[2] = min_v;                            // min
    feat[3] = max_v;                            // max
    feat[4] = max_v - min_v;                    // range

    float prev = (float)x[0];
    for (int i = 1; i < 64; i++) {
        float cur = (float)x[i];
        float diff = cur - prev;
        float adiff = diff >= 0 ? diff : -diff;
        sum_abs_diff += adiff;
        if (adiff > max_abs_diff) max_abs_diff = adiff;
        sum_sq_diff += diff * diff;
        autocorr += prev * cur;
        prev = cur;
    }
    feat[5] = sum_abs_diff;                     // sum_abs_diff
    feat[6] = max_abs_diff;                     // max_abs_diff
    feat[7] = sum_first / 32.0f - sum_second / 32.0f; // diff_means
    feat[8] = autocorr / 63.0f;                 // autocorr_lag1
    feat[9] = sum_sq_diff;                      // sum_sq_diff
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53544C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (H != 0 || C != 2 || d != 10) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 16L + 4L * (2L * d + (long)d * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *means = (const float *)(hd + 4);
    const float *stds  = means + d;
    const float *W     = stds + d;
    const float *b     = W + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], feat_norm[10], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < d; j++) {
            float std = stds[j];
            if (std == 0.0f) std = 1.0f;
            feat_norm[j] = (feat[j] - means[j]) / std;
        }
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int j = 0; j < d; j++) s += feat_norm[j] * W[(long)j * C + c];
            scores[c] = s;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```