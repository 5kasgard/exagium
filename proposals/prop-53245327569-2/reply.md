```hypothesis
The specfeat family extracts 20 handcrafted features (statistics, differences, autocorrelations, DFT magnitudes at key frequencies, quantile fractions, zero crossings, median deviation) from each 64‑byte window and feeds them to a logistic regression. These features directly target the three anomaly types (spike, level shift, frequency change) and are far more expressive than raw byte linear models. Inference requires only 20 feature computations and a 2×20 matrix multiply, so it should be very fast. If dev accuracy does not clearly beat the label‑linear baseline (≈0.9695) or reach the current front (0.9785 at 6403 instructions), the feature set is insufficient.
```
```python
import json
import math
import struct
import sys

import numpy as np

SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 200

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(bytes_arr):
    vals = (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0
    n = len(vals)
    feats = []
    feats.append(vals.mean())
    feats.append(vals.std())
    feats.append(vals.max())
    feats.append(vals.min())
    diff = vals[1:] - vals[:-1]
    feats.append(diff.mean())
    feats.append(diff.std())
    feats.append(np.abs(diff).max())
    diff2 = diff[1:] - diff[:-1]
    feats.append(diff2.mean())
    feats.append(diff2.std())
    x1, x2 = vals[:-1], vals[1:]
    corr1 = np.corrcoef(x1, x2)[0,1]
    feats.append(0.0 if np.isnan(corr1) else corr1)
    x1, x2 = vals[:-2], vals[2:]
    corr2 = np.corrcoef(x1, x2)[0,1]
    feats.append(0.0 if np.isnan(corr2) else corr2)
    fft = np.fft.rfft(vals)
    mags = np.abs(fft)
    for k in [1,2,3,4,8]:
        feats.append(mags[k])
    feats.append((bytes_arr > 200).mean())
    feats.append((bytes_arr < 55).mean())
    centered = vals - vals.mean()
    feats.append(float(((centered[:-1] * centered[1:]) < 0).sum()))
    median = np.median(vals)
    feats.append(np.abs(vals - median).max())
    return np.array(feats, dtype=np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2

    X_bytes = [np.frombuffer(r, dtype=np.uint8) for r in records(sys.argv[2])]
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X_bytes)
    assert n == 4000

    F = 20
    X_feat = np.zeros((n, F), dtype=np.float32)
    for i in range(n):
        X_feat[i] = extract_features(X_bytes[i])

    split = int(0.8 * n)
    idx = np.arange(n)
    train_idx, tune_idx = idx[:split], idx[split:]

    X_train, y_train = X_feat[train_idx], y[train_idx]
    X_tune, y_tune = X_feat[tune_idx], y[tune_idx]

    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0
    X_train_norm = (X_train - mean) / std
    X_tune_norm = (X_tune - mean) / std

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, labels):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(labels)), labels] -= 1.0
        return (probs / len(labels)).astype(np.float32)

    best_acc = -1.0
    best_W, best_b = W.copy(), b.copy()
    best_epoch = 0
    t = 0
    n_train = len(train_idx)
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx_batch = order[s:s+BATCH]
            x_batch = X_train_norm[idx_batch]
            y_batch = y_train[idx_batch]
            logits = x_batch @ W.T + b
            g = softmax_grad(logits, y_batch)
            grad_W = x_batch.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        logits_tune = X_tune_norm @ W.T + b
        acc = (logits_tune.argmax(axis=1) == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_W, best_b = W.copy(), b.copy()
            best_epoch = epoch

    # Retrain on full data for best_epoch+1 epochs
    mean_full = X_feat.mean(axis=0)
    std_full = X_feat.std(axis=0)
    std_full[std_full == 0] = 1.0
    X_full_norm = (X_feat - mean_full) / std_full
    W = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s+BATCH]
            x_batch = X_full_norm[idx_batch]
            y_batch = y[idx_batch]
            logits = x_batch @ W.T + b
            g = softmax_grad(logits, y_batch)
            grad_W = x_batch.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x53504543
    out = struct.pack("<3i", magic, F, C)
    out += mean_full.astype("<f4").tobytes()
    out += std_full.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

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

static int cmp_float(const void *a, const void *b) {
    float fa = *(const float*)a, fb = *(const float*)b;
    return (fa > fb) - (fa < fb);
}

static void compute_features(const unsigned char *bytes, float *feats) {
    float vals[64];
    for (int i = 0; i < 64; i++) vals[i] = (bytes[i] / 255.0f) * 8.0f - 4.0f;

    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += vals[i];
    float mean = sum / 64.0f;
    feats[0] = mean;

    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = vals[i] - mean; var += d * d; }
    feats[1] = sqrtf(var / 64.0f);

    float maxv = vals[0], minv = vals[0];
    for (int i = 1; i < 64; i++) {
        if (vals[i] > maxv) maxv = vals[i];
        if (vals[i] < minv) minv = vals[i];
    }
    feats[2] = maxv; feats[3] = minv;

    float diff[63];
    for (int i = 0; i < 63; i++) diff[i] = vals[i+1] - vals[i];
    sum = 0.0f; for (int i = 0; i < 63; i++) sum += diff[i];
    float mean_diff = sum / 63.0f; feats[4] = mean_diff;
    var = 0.0f; for (int i = 0; i < 63; i++) { float d = diff[i] - mean_diff; var += d * d; }
    feats[5] = sqrtf(var / 63.0f);
    float max_abs_diff = 0.0f; for (int i = 0; i < 63; i++) { float ad = fabsf(diff[i]); if (ad > max_abs_diff) max_abs_diff = ad; }
    feats[6] = max_abs_diff;

    float diff2[62];
    for (int i = 0; i < 62; i++) diff2[i] = diff[i+1] - diff[i];
    sum = 0.0f; for (int i = 0; i < 62; i++) sum += diff2[i];
    float mean_diff2 = sum / 62.0f; feats[7] = mean_diff2;
    var = 0.0f; for (int i = 0; i < 62; i++) { float d = diff2[i] - mean_diff2; var += d * d; }
    feats[8] = sqrtf(var / 62.0f);

    float x1[63], x2[63];
    for (int i = 0; i < 63; i++) { x1[i] = vals[i]; x2[i] = vals[i+1]; }
    float mean1 = 0.0f, mean2 = 0.0f;
    for (int i = 0; i < 63; i++) { mean1 += x1[i]; mean2 += x2[i]; }
    mean1 /= 63.0f; mean2 /= 63.0f;
    float cov = 0.0f, var1 = 0.0f, var2 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d1 = x1[i] - mean1, d2 = x2[i] - mean2;
        cov += d1 * d2; var1 += d1 * d1; var2 += d2 * d2;
    }
    feats[9] = (var1 > 0 && var2 > 0) ? cov / sqrtf(var1 * var2) : 0.0f;

    for (int i = 0; i < 62; i++) { x1[i] = vals[i]; x2[i] = vals[i+2]; }
    mean1 = 0.0f; mean2 = 0.0f;
    for (int i = 0; i < 62; i++) { mean1 += x1[i]; mean2 += x2[i]; }
    mean1 /= 62.0f; mean2 /= 62.0f;
    cov = 0.0f; var1 = 0.0f; var2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d1 = x1[i] - mean1, d2 = x2[i] - mean2;
        cov += d1 * d2; var1 += d1 * d1; var2 += d2 * d2;
    }
    feats[10] = (var1 > 0 && var2 > 0) ? cov / sqrtf(var1 * var2) : 0.0f;

    for (int idx = 0; idx < 5; idx++) {
        int k = (idx == 0) ? 1 : (idx == 1) ? 2 : (idx == 2) ? 3 : (idx == 3) ? 4 : 8;
        float real = 0.0f, imag = 0.0f;
        for (int n = 0; n < 64; n++) {
            float angle = 2.0f * M_PI * k * n / 64.0f;
            real += vals[n] * cosf(angle);
            imag += vals[n] * sinf(angle);
        }
        feats[11 + idx] = sqrtf(real*real + imag*imag);
    }

    int cnt_high = 0, cnt_low = 0;
    for (int i = 0; i < 64; i++) {
        if (bytes[i] > 200) cnt_high++;
        if (bytes[i] < 55) cnt_low++;
    }
    feats[16] = cnt_high / 64.0f;
    feats[17] = cnt_low / 64.0f;

    float centered[64];
    for (int i = 0; i < 64; i++) centered[i] = vals[i] - mean;
    int zero_cross = 0;
    for (int i = 0; i < 63; i++) if (centered[i] * centered[i+1] < 0) zero_cross++;
    feats[18] = (float)zero_cross;

    float sorted[64];
    memcpy(sorted, vals, 64 * sizeof(float));
    qsort(sorted, 64, sizeof(float), cmp_float);
    float median = (sorted[31] + sorted[32]) / 2.0f;
    float max_dev = 0.0f;
    for (int i = 0; i < 64; i++) {
        float dev = fabsf(vals[i] - median);
        if (dev > max_dev) max_dev = dev;
    }
    feats[19] = max_dev;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x53504543) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hdr[1], C = hdr[2];
    if (F != 20 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + (long)F * 4 * 2 + (long)C * F * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

   