```hypothesis
Family: label-statlin. A linear model on 16 handcrafted statistical features (mean, std, max, min, first/second difference stats, autocorrelation) extracted from the 64-byte window. Since anomalies are spikes, level shifts, and frequency changes, these features capture distributional and temporal changes more efficiently than per-byte weights. If dev accuracy does not exceed label-linear by >0.5% or inference cost exceeds label-linear, the hypothesis fails.
```

```python
"""label-statlin: linear model on statistical features of 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544C31  # "STL1"
FEATURE_NAMES = [
    "mean", "std", "max", "min",
    "mean_d1", "std_d1", "max_d1", "min_d1", "mean_abs_d1", "max_abs_d1",
    "mean_d2", "std_d2", "max_abs_d2",
    "autocorr",
    "range", "sum_f_lag"
]
F = len(FEATURE_NAMES)  # 16

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(x):  # x: (64,) uint8
    f = x.astype(np.float32)
    n = len(f)
    # raw
    sum_f = f.sum()
    sum_f_sq = (f * f).sum()
    max_f = f.max()
    min_f = f.min()
    mean = sum_f / n
    var = max(0.0, sum_f_sq / n - mean * mean)
    std = math.sqrt(var)
    # first difference
    d1 = f[1:] - f[:-1]
    n1 = len(d1)
    sum_d1 = d1.sum()
    sum_d1_sq = (d1 * d1).sum()
    max_d1 = d1.max()
    min_d1 = d1.min()
    abs_d1 = np.abs(d1)
    mean_abs_d1 = abs_d1.mean()
    max_abs_d1 = abs_d1.max()
    # second difference
    d2 = d1[1:] - d1[:-1]
    n2 = len(d2)
    sum_d2 = d2.sum()
    sum_d2_sq = (d2 * d2).sum()
    max_abs_d2 = np.abs(d2).max()
    # autocorrelation at lag 1
    sum_f_lag = (f[:-1] * f[1:]).sum()
    autocorr = (sum_f_lag / n1 - mean * mean) / (var + 1e-8) if var > 0 else 0.0
    # range
    range_f = max_f - min_f
    return np.array([
        mean, std, max_f, min_f,
        sum_d1 / n1, math.sqrt(max(0.0, sum_d1_sq / n1 - (sum_d1 / n1) ** 2)), max_d1, min_d1,
        mean_abs_d1, max_abs_d1,
        sum_d2 / n2, math.sqrt(max(0.0, sum_d2_sq / n2 - (sum_d2 / n2) ** 2)), max_abs_d2,
        autocorr,
        range_f, sum_f_lag
    ], dtype=np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]
    # compute features
    X = np.stack([compute_features(X_bytes[i]) for i in range(n)])
    # standardize
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)
    # train linear model (logistic regression) with Adam
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            scores = z @ W.T + b
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = (probs / len(yy)).astype(np.float32)
            # gradients
            gW = grad.T @ z + L2 * W
            gb = grad.sum(axis=0)
            grads = [gW, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # save weights
    # format: magic (int32), F (int32), C (int32), then float32 arrays: mu[F], sd[F], W[C][F], b[C]
    out = struct.pack("<3i", MAGIC, F, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-statlin inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte class (0 or 1). */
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
    if (nw < 12 || hd[0] != 0x53544C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (C < 1 || C > 256 || F != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * (F + F + (long)C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 3);
    const float *sd = mu + F;
    const float *W = sd + F;
    const float *b = W + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // compute features
        float f[64];
        for (int j = 0; j < 64; j++) f[j] = (float)xi[j];
        // raw
        float sum_f = 0, sum_f_sq = 0, max_f = f[0], min_f = f[0];
        for (int j = 0; j < 64; j++) {
            sum_f += f[j];
            sum_f_sq += f[j] * f[j];
            if (f[j] > max_f) max_f = f[j];
            if (f[j] < min_f) min_f = f[j];
        }
        float mean = sum_f / 64.0f;
        float var = sum_f_sq / 64.0f - mean * mean;
        if (var < 0) var = 0;
        float std = sqrtf(var);
        // first difference
        float d1[63];
        float sum_d1 = 0, sum_d1_sq = 0, max_d1 = d1[0], min_d1 = d1[0];
        float sum_abs_d1 = 0, max_abs_d1 = 0;
        for (int j = 0; j < 63; j++) {
            d1[j] = f[j+1] - f[j];
            sum_d1 += d1[j];
            sum_d1_sq += d1[j] * d1[j];
            if (d1[j] > max_d1) max_d1 = d1[j];
            if (d1[j] < min_d1) min_d1 = d1[j];
            float ad = fabsf(d1[j]);
            sum_abs_d1 += ad;
            if (ad > max_abs_d1) max_abs_d1 = ad;
        }
        float mean_d1 = sum_d1 / 63.0f;
        float var_d1 = sum_d1_sq / 63.0f - mean_d1 * mean_d1;
        if (var_d1 < 0) var_d1 = 0;
        float std_d1 = sqrtf(var_d1);
        // second difference
        float d2[62];
        float sum_d2 = 0, sum_d2_sq = 0, max_abs_d2 = 0;
        for (int j = 0; j < 62; j++) {
            d2[j] = d1[j+1] - d1[j];
            sum_d2 += d2[j];
            sum_d2_sq += d2[j] * d2[j];
            float ad = fabsf(d2[j]);
            if (ad > max_abs_d2) max_abs_d2 = ad;
        }
        float mean_d2 = sum_d2 / 62.0f;
        float var_d2 = sum_d2_sq / 62.0f - mean_d2 * mean_d2;
        if (var_d2 < 0) var_d2 = 0;
        float std_d2 = sqrtf(var_d2);
        // autocorrelation at lag 1
        float sum_f_lag = 0;
        for (int j = 0; j < 63; j++) sum_f_lag += f[j] * f[j+1];
        float autocorr = (var > 0) ? (sum_f_lag / 63.0f - mean * mean) / var : 0.0f;
        // range
        float range_f = max_f - min_f;
        // feature vector
        feat[0] = mean; feat[1] = std; feat[2] = max_f; feat[3] = min_f;
        feat[4] = mean_d1; feat[5] = std_d1; feat[6] = max_d1; feat[7] = min_d1;
        feat[8] = sum_abs_d1 / 63.0f; feat[9] = max_abs_d1;
        feat[10] = mean_d2; feat[11] = std_d2; feat[12] = max_abs_d2;
        feat[13] = autocorr;
        feat[14] = range_f; feat[15] = sum_f_lag;
        // standardize
        for (int j = 0; j < F; j++) {
            feat[j] = (feat[j] - mu[j]) / sd[j];
        }
        // linear scores
        float best_score = -1e30f; unsigned char best = 0;
        for (int c = 0; c < C; c++) {
            float score = b[c];
            const float *w = W + (long)c * F;
            for (int j = 0; j < F; j++) score += feat[j] * w[j];
            if (score > best_score) { best_score = score; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```