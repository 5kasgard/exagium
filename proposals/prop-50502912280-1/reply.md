```hypothesis
Family: label-featlr (feature-based logistic regression).  
Why: The anomalies (spike, level shift, frequency change) manifest as distinct statistical deviations in the 64-sample window. Eight handcrafted features (mean, std, max, min, max absolute difference, mean absolute difference, lag-1 autocorrelation, half-window mean difference) capture these patterns more directly than per-byte linear weights. The model is a tiny softmax regression on 8 features, so inference cost is ~8*2 multiply-adds per item, far below label-linear's 64*256 table lookups.  
Failure signal: If dev accuracy does not exceed label-linear, the anomalies require richer temporal modeling than these summary statistics provide.
```

```python
"""label-featlr: feature-based logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Extracts 8 statistical features per 64-byte window, normalizes with training
mean/std, trains a 2-class softmax regression with Adam (same hyperparams as
label-linear). Exports: magic 0x46454154, F, C, mean[F], std[F], W[C][F], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454154  # 'FEAT'
F = 8               # number of features
C = 2               # classes


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(x_bytes):
    """x_bytes: (n, 64) uint8 -> (n, 8) float32 features."""
    x = x_bytes.astype(np.float32)          # (n, 64)
    n = x.shape[0]
    feat = np.zeros((n, F), dtype=np.float32)

    # 1: mean, 2: std, 3: max, 4: min
    feat[:, 0] = x.mean(axis=1)
    feat[:, 1] = x.std(axis=1)
    feat[:, 2] = x.max(axis=1)
    feat[:, 3] = x.min(axis=1)

    # differences
    diff = x[:, 1:] - x[:, :-1]             # (n, 63)
    abs_diff = np.abs(diff)
    feat[:, 4] = abs_diff.max(axis=1)       # max absolute difference
    feat[:, 5] = abs_diff.mean(axis=1)      # mean absolute difference

    # 6: lag-1 autocorrelation
    xm = x - feat[:, 0:1]                   # center
    cov = (xm[:, 1:] * xm[:, :-1]).sum(axis=1)
    var = (xm * xm).sum(axis=1)
    feat[:, 6] = np.where(var > 0, cov / var, 0.0)

    # 7: half-window mean difference (second half - first half)
    feat[:, 7] = x[:, 32:].mean(axis=1) - x[:, :32].mean(axis=1)

    return feat


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # feature extraction
    X = compute_features(X_bytes)           # (n, F) float32

    # normalization stats on full training set
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X = (X - mean) / std

    # softmax regression parameters
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, y_idx):
        # logits: (batch, C), y_idx: (batch,)
        max_log = logits.max(axis=1, keepdims=True)
        exp_log = np.exp(logits - max_log)
        probs = exp_log / exp_log.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits = xb @ W.T + b
            g = softmax_grad(logits, yb)            # (batch, C)
            grad_W = g.T @ xb + L2 * W              # (C, F)
            grad_b = g.sum(axis=0)                  # (C,)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights.bin
    # header: magic, F, C
    # then mean[F], std[F], W[C*F] (row-major), b[C]
    out = struct.pack("<3i", MAGIC, F, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlr inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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

/* compute 8 features from 64 uint8 samples into float feat[8] */
static void compute_features(const unsigned char *x, float feat[8]) {
    float sum = 0.0f, sum_sq = 0.0f;
    float max_v = x[0], min_v = x[0];
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        sum += v;
        sum_sq += v * v;
        if (v > max_v) max_v = v;
        if (v < min_v) min_v = v;
    }
    float mean = sum / 64.0f;
    float var = sum_sq / 64.0f - mean * mean;
    float std = var > 0.0f ? sqrtf(var) : 0.0f;

    feat[0] = mean;
    feat[1] = std;
    feat[2] = max_v;
    feat[3] = min_v;

    float max_abs_diff = 0.0f, sum_abs_diff = 0.0f;
    float cov = 0.0f, var_full = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = (float)x[i+1] - (float)x[i];
        float ad = fabsf(d);
        if (ad > max_abs_diff) max_abs_diff = ad;
        sum_abs_diff += ad;

        float c1 = (float)x[i] - mean;
        float c2 = (float)x[i+1] - mean;
        cov += c1 * c2;
        var_full += c1 * c1;
    }
    var_full += ((float)x[63] - mean) * ((float)x[63] - mean); // last element
    feat[4] = max_abs_diff;
    feat[5] = sum_abs_diff / 63.0f;
    feat[6] = (var_full > 0.0f) ? (cov / var_full) : 0.0f;

    float sum_first = 0.0f, sum_second = 0.0f;
    for (int i = 0; i < 32; i++) sum_first += (float)x[i];
    for (int i = 32; i < 64; i++) sum_second += (float)x[i];
    feat[7] = (sum_second - sum_first) / 32.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }

    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x46454154) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hdr[1], C = hdr[2];
    if (F != 8 || C != 2) { fprintf(stderr, "unexpected F=%d C=%d\n", F, C); return 3; }

    long expected = 12L + 4L * (F + F + C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hdr + 3);
    const float *std  = mean + F;
    const float *W    = std + F;          // size C*F, row-major
    const float *b    = W + C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[8], normalized[8], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        compute_features(xi, feat);
        for (int f = 0; f < F; f++) {
            normalized[f] = (feat[f] - mean[f]) / std[f];
        }
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int f = 0; f < F; f++) sum += normalized[f] * W[c * F + f];
            scores[c] = sum;
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```