```hypothesis
The label-stat family computes 10 handcrafted features per 64-byte window (mean, std, max, min, range, mean absolute deviation, max absolute first difference, zero-crossing count, lag-1 autocorrelation, sum of squared first differences) and trains a small MLP with 16 ReLU hidden units. These features directly target the three anomaly types: spike (max diff), level shift (mean/range), frequency change (autocorrelation/zero-crossings). A 16-unit MLP on these features should surpass the per-byte linear model because it combines statistics non-linearly. If dev accuracy does not beat label-linear, it indicates the per-byte linear weights already capture the anomalies sufficiently.
```
```python
"""label-stat: handcrafted features + small MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format: magic 0x53544154, F, H, C; float32 mean[F], inv_std[F];
if H>0: W1[F*H], b1[H], W2[H*C], b2[C]; else: W[F*C], b[C]."""
import json, math, struct, sys

import numpy as np

F = 10          # number of features
H = 16          # hidden units (0 for logistic regression)
C = 2           # classes
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    """Convert uint8 array (0..255) to float32 in [-4, 4]."""
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def compute_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, F) float32 features."""
    n = X_bytes.shape[0]
    X = dequantize(X_bytes)  # (n, 64)
    feat = np.zeros((n, F), dtype=np.float32)
    # Pass 1: mean, max, min, max_abs_diff, sum_sq_diff
    mean = X.mean(axis=1)
    maxv = X.max(axis=1)
    minv = X.min(axis=1)
    diff = X[:, 1:] - X[:, :-1]  # (n, 63)
    max_abs_diff = np.abs(diff).max(axis=1)
    sum_sq_diff = (diff * diff).sum(axis=1)
    # Pass 2: std, mad, zero_cross, acf
    dev = X - mean[:, None]
    var = (dev * dev).mean(axis=1)
    std = np.sqrt(var)
    mad = np.abs(dev).mean(axis=1)
    # zero crossings of dev
    sign = (dev >= 0).astype(np.int8)
    zero_cross = (sign[:, 1:] != sign[:, :-1]).sum(axis=1)
    # lag-1 autocorrelation
    acf_num = (dev[:, :-1] * dev[:, 1:]).sum(axis=1)
    acf_den = (dev[:, :-1] * dev[:, :-1]).sum(axis=1)
    acf = np.where(acf_den > 0, acf_num / acf_den, 0.0)
    range_ = maxv - minv
    feat[:, 0] = mean
    feat[:, 1] = std
    feat[:, 2] = maxv
    feat[:, 3] = minv
    feat[:, 4] = range_
    feat[:, 5] = mad
    feat[:, 6] = max_abs_diff
    feat[:, 7] = zero_cross.astype(np.float32)
    feat[:, 8] = acf
    feat[:, 9] = sum_sq_diff
    return feat

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    assert card["classes"] == 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    # Compute features
    Z = compute_features(X_bytes)
    # Normalize features using training set statistics
    mean = Z.mean(axis=0)
    std = Z.std(axis=0)
    std[std == 0] = 1.0
    inv_std = 1.0 / std
    Z = (Z - mean) * inv_std
    # Model parameters
    rng = np.random.default_rng(SEED)
    if H:
        W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W = np.zeros((F, C), np.float32)
        b = np.zeros(C, np.float32)
        params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = sg(h @ W2 + b2)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = sg(z @ W + b)
                grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    # Write weights
    magic = 0x53544154  # "STAT"
    header = struct.pack("<4i", magic, F, H, C)
    body = mean.astype("<f4").tobytes() + inv_std.astype("<f4").tobytes()
    if H:
        body += params[0].astype("<f4").tobytes() + params[1].astype("<f4").tobytes()
        body += params[2].astype("<f4").tobytes() + params[3].astype("<f4").tobytes()
    else:
        body += params[0].astype("<f4").tobytes() + params[1].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-stat infer: ./infer weights.bin in.rec N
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

static void compute_features(const unsigned char *bytes, float *feat, const float *mean, const float *inv_std) {
    // dequantize to float in [-4,4]
    float x[64];
    for (int i = 0; i < 64; i++) {
        x[i] = (bytes[i] / 255.0f) * 8.0f - 4.0f;
    }
    // pass 1: mean, max, min, max_abs_diff, sum_sq_diff
    float sum = 0, maxv = -1e30f, minv = 1e30f;
    float max_abs_diff = 0, sum_sq_diff = 0;
    for (int i = 0; i < 64; i++) {
        sum += x[i];
        if (x[i] > maxv) maxv = x[i];
        if (x[i] < minv) minv = x[i];
    }
    float mean_val = sum / 64.0f;
    for (int i = 0; i < 63; i++) {
        float diff = x[i+1] - x[i];
        float ad = diff >= 0 ? diff : -diff;
        if (ad > max_abs_diff) max_abs_diff = ad;
        sum_sq_diff += diff * diff;
    }
    // pass 2: std, mad, zero_cross, acf
    float var = 0, mad = 0;
    float zero_cross = 0;
    float acf_num = 0, acf_den = 0;
    float prev_dev = x[0] - mean_val;
    for (int i = 1; i < 64; i++) {
        float dev = x[i] - mean_val;
        var += dev * dev;
        mad += dev >= 0 ? dev : -dev;
        if ((prev_dev >= 0 && dev < 0) || (prev_dev < 0 && dev >= 0)) zero_cross += 1;
        acf_num += prev_dev * dev;
        acf_den += prev_dev * prev_dev;
        prev_dev = dev;
    }
    // first sample contribution to var and mad
    var += prev_dev * prev_dev; // actually prev_dev now is last dev, need first dev
    // fix: recompute first dev
    float first_dev = x[0] - mean_val;
    var = 0; mad = 0;
    for (int i = 0; i < 64; i++) {
        float dev = x[i] - mean_val;
        var += dev * dev;
        mad += dev >= 0 ? dev : -dev;
    }
    float std = sqrtf(var / 64.0f);
    mad /= 64.0f;
    float acf = (acf_den > 0) ? acf_num / acf_den : 0.0f;
    float range = maxv - minv;
    // raw features
    float raw[10] = {mean_val, std, maxv, minv, range, mad, max_abs_diff, zero_cross, acf, sum_sq_diff};
    // normalize
    for (int i = 0; i < 10; i++) {
        feat[i] = (raw[i] - mean[i]) * inv_std[i];
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53544154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 10 || C != 2 || H < 0 || H > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    // expected size: header 16 + mean[F]*4 + inv_std[F]*4 + params
    long param_bytes = H ? (F*H + H + H*C + C) : (F*C + C);
    long expected = 16 + 4L*F*2 + 4L*param_bytes;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mean = (const float *)(hd + 4);
    const float *inv_std = mean + F;
    const float *W1 = inv_std + F;
    const float *b1 = W1 + (H ? F*H : 0);
    const float *W2 = b1 + (H ? H : 0);
    const float *b2 = W2 + (H ? H*C : 0);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat, mean, inv_std);
        if (H) {
            // hidden layer
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int f = 0; f < F; f++) sum += feat[f] * W1[f*H + h];
                hidden[h] = sum > 0 ? sum : 0;
            }
            // output layer
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[h*C + c];
                scores[c] = sum;
            }
        } else {
            // linear
            for (int c = 0; c < C; c++) {
                float sum = b1[c]; // b1 is actually b when H=0
                for (int f = 0; f < F; f++) sum += feat[f] * W1[f*C + c];
                scores[c] = sum;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```