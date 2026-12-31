```hypothesis
The anomaly types (spike, level shift, frequency change) manifest as distinct changes in simple statistics of the 64-sample window (mean, variance, autocorrelation, extreme values). A linear model on 12 hand-crafted statistics captures these changes more efficiently than a linear model on 64 per-sample values, yielding higher dev accuracy at lower inference cost (fewer FLOPs and memory accesses). If dev accuracy does not exceed label-linear, the hypothesis fails.
```
```python
"""label-stat: statistical features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (12): mean, std, min, max, median, mad, autocorr_lag1, autocorr_lag2,
               skew, kurtosis, num_spikes_high, num_spikes_low.
All computed on the 64-byte window (uint8). Deterministic, single-threaded."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53544154  # "STAT"
N_FEAT = 12


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X_uint8):
    """X_uint8: (n, 64) uint8 -> (n, 12) float32 features."""
    n = X_uint8.shape[0]
    X = X_uint8.astype(np.float32)
    feats = np.zeros((n, N_FEAT), dtype=np.float32)

    mean = X.mean(axis=1)
    std = X.std(axis=1) + 1e-8
    feats[:, 0] = mean
    feats[:, 1] = std
    feats[:, 2] = X.min(axis=1)
    feats[:, 3] = X.max(axis=1)

    # median and MAD
    sorted_X = np.sort(X, axis=1)
    median = (sorted_X[:, 31] + sorted_X[:, 32]) * 0.5
    feats[:, 4] = median
    mad = np.median(np.abs(X - median[:, None]), axis=1)
    feats[:, 5] = mad

    # autocorrelation lag 1 and 2
    Xc = X - mean[:, None]
    var = (Xc * Xc).sum(axis=1)
    ac1 = (Xc[:, :-1] * Xc[:, 1:]).sum(axis=1) / var
    ac2 = (Xc[:, :-2] * Xc[:, 2:]).sum(axis=1) / var
    feats[:, 6] = ac1
    feats[:, 7] = ac2

    # skew and kurtosis
    Xc3 = Xc ** 3
    Xc4 = Xc ** 4
    skew = Xc3.sum(axis=1) / (n * std ** 3)
    kurt = Xc4.sum(axis=1) / (n * std ** 4) - 3.0
    feats[:, 8] = skew
    feats[:, 9] = kurt

    # spike counts (beyond 3 sigma)
    high_thresh = mean + 3 * std
    low_thresh = mean - 3 * std
    feats[:, 10] = (X > high_thresh[:, None]).sum(axis=1)
    feats[:, 11] = (X < low_thresh[:, None]).sum(axis=1)

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    assert card["classes"] == 2
    C = card["classes"]

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # compute features
    Z = compute_features(X_bytes).astype(np.float32)
    n, d = Z.shape
    assert d == N_FEAT

    # normalize features (z-score)
    f_mean = Z.mean(axis=0)
    f_std = Z.std(axis=0) + 1e-8
    Z = (Z - f_mean) / f_std

    # logistic regression weights
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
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
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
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
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights: magic, n_feat, n_class, f_mean[d], f_std[d], W[d*C], b[C]
    out = struct.pack("<3i", MAGIC, N_FEAT, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-stat inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weights format: int32 magic(0x53544154), n_feat, n_class;
 *                 float32 f_mean[n_feat], f_std[n_feat];
 *                 float32 W[n_feat * n_class], b[n_class] (row-major). */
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

/* compute the 12 features from 64 uint8 samples */
static void compute_features(const unsigned char *x, float *feat) {
    float sum = 0.0f, sum2 = 0.0f;
    float minv = 255.0f, maxv = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        sum += v;
        sum2 += v * v;
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
    }
    float mean = sum / 64.0f;
    float var = sum2 / 64.0f - mean * mean;
    float std = sqrtf(var + 1e-8f);

    feat[0] = mean;
    feat[1] = std;
    feat[2] = minv;
    feat[3] = maxv;

    /* median and MAD: sort a copy */
    float sorted[64];
    for (int i = 0; i < 64; i++) sorted[i] = (float)x[i];
    for (int i = 0; i < 63; i++)
        for (int j = i + 1; j < 64; j++)
            if (sorted[j] < sorted[i]) { float t = sorted[i]; sorted[i] = sorted[j]; sorted[j] = t; }
    float median = (sorted[31] + sorted[32]) * 0.5f;
    feat[4] = median;

    float abs_dev[64];
    for (int i = 0; i < 64; i++) abs_dev[i] = fabsf((float)x[i] - median);
    for (int i = 0; i < 63; i++)
        for (int j = i + 1; j < 64; j++)
            if (abs_dev[j] < abs_dev[i]) { float t = abs_dev[i]; abs_dev[i] = abs_dev[j]; abs_dev[j] = t; }
    float mad = (abs_dev[31] + abs_dev[32]) * 0.5f;
    feat[5] = mad;

    /* autocorrelation lag 1 and 2 */
    float ac_num1 = 0.0f, ac_num2 = 0.0f, ac_den = 0.0f;
    for (int i = 0; i < 64; i++) {
        float xc = (float)x[i] - mean;
        ac_den += xc * xc;
        if (i < 63) ac_num1 += xc * ((float)x[i + 1] - mean);
        if (i < 62) ac_num2 += xc * ((float)x[i + 2] - mean);
    }
    feat[6] = ac_den > 0 ? ac_num1 / ac_den : 0.0f;
    feat[7] = ac_den > 0 ? ac_num2 / ac_den : 0.0f;

    /* skew and kurtosis */
    float m3 = 0.0f, m4 = 0.0f;
    for (int i = 0; i < 64; i++) {
        float xc = (float)x[i] - mean;
        float xc2 = xc * xc;
        m3 += xc2 * xc;
        m4 += xc2 * xc2;
    }
    feat[8] = (std > 0) ? m3 / (64.0f * std * std * std) : 0.0f;
    feat[9] = (std > 0) ? m4 / (64.0f * std * std * std * std) - 3.0f : 0.0f;

    /* spike counts */
    float high_thresh = mean + 3.0f * std;
    float low_thresh = mean - 3.0f * std;
    int cnt_high = 0, cnt_low = 0;
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        if (v > high_thresh) cnt_high++;
        if (v < low_thresh) cnt_low++;
    }
    feat[10] = (float)cnt_high;
    feat[11] = (float)cnt_low;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hdr = (int32_t *)wb;
    if (nw < 12 || hdr[0] != 0x53544154) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hdr[1], C = hdr[2];
    if (F != 12 || C != 2) { fprintf(stderr, "unexpected feature/class count\n"); return 3; }
    long expected = 12 + 4L * (2 * F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *f_mean = (const float *)(hdr + 3);
    const float *f_std = f_mean + F;
    const float *W = f_std + F;
    const float *b = W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        compute_features(xi, feat);
        for (int j = 0; j < F; j++) feat[j] = (feat[j] - f_mean[j]) / f_std[j];

        logits[0] = b[0]; logits[1] = b[1];
        for (int j = 0; j < F; j++) {
            logits[0] += feat[j] * W[j * C + 0];
            logits[1] += feat[j] * W[j * C + 1];
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```