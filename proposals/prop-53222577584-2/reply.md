```hypothesis
Family: tsfeat (time-series feature logistic regression). The anomaly types (spike, level shift, frequency change) are well captured by a small set of handcrafted time-domain features: mean, variance, range, max absolute, mean abs first diff, max abs first diff, mean abs second diff, lag-1 autocorrelation, zero-crossing rate, and spectral flatness via a 4-bin DFT. A linear model on these 10 features should match or exceed label-linear accuracy with far fewer parameters and lower inference cost (no per-byte lookup tables, just 10 floats per class). Failure would be dev accuracy ≤ label-linear (0.9695) or instructions/item not substantially lower.
```

```python
"""tsfeat: time-series feature logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

MAGIC = 0x5453464C  # 'TSFL'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def bytes_to_float(arr):
    # arr: uint8 array of shape (n, 64)
    return (arr.astype(np.float32) / 255.0) * 8.0 - 4.0  # range approx [-4,4]

def extract_features(x):  # x: (n, 64) float32
    n = x.shape[0]
    feats = np.zeros((n, 10), dtype=np.float32)
    # 0: mean
    feats[:, 0] = x.mean(axis=1)
    # 1: variance
    feats[:, 1] = x.var(axis=1)
    # 2: range (max - min)
    feats[:, 2] = x.max(axis=1) - x.min(axis=1)
    # 3: max absolute value
    feats[:, 3] = np.abs(x).max(axis=1)
    # first differences
    diff1 = x[:, 1:] - x[:, :-1]  # (n, 63)
    # 4: mean absolute first diff
    feats[:, 4] = np.abs(diff1).mean(axis=1)
    # 5: max absolute first diff
    feats[:, 5] = np.abs(diff1).max(axis=1)
    # second differences
    diff2 = diff1[:, 1:] - diff1[:, :-1]  # (n, 62)
    # 6: mean absolute second diff
    feats[:, 6] = np.abs(diff2).mean(axis=1)
    # 7: lag-1 autocorrelation (Pearson)
    x_lag = x[:, :-1]
    x_curr = x[:, 1:]
    mx_lag = x_lag.mean(axis=1, keepdims=True)
    mx_curr = x_curr.mean(axis=1, keepdims=True)
    cov = ((x_lag - mx_lag) * (x_curr - mx_curr)).mean(axis=1)
    var_lag = ((x_lag - mx_lag) ** 2).mean(axis=1)
    var_curr = ((x_curr - mx_curr) ** 2).mean(axis=1)
    feats[:, 7] = cov / (np.sqrt(var_lag * var_curr) + 1e-8)
    # 8: zero-crossing rate of diff1 (sign changes)
    signs = np.sign(diff1)
    zc = (signs[:, 1:] * signs[:, :-1] < 0).sum(axis=1)
    feats[:, 8] = zc / 62.0  # normalized by max possible
    # 9: spectral flatness via 4-bin DFT magnitude (real FFT)
    # Compute DFT at frequencies k=0,1,2,3 (normalized)
    # We'll use a simple 4-point DFT on the whole 64 samples? Instead, compute 4-bin DFT using Goertzel-like?
    # Simpler: compute power in 4 equal frequency bands via DFT magnitude squared.
    # We'll compute FFT using numpy for training, but for inference we need a simple method.
    # Let's use 4-bin DFT: for each k in {0, 8, 16, 24} (since 64 samples, these are orthogonal)
    # Actually, we can compute real DFT at 4 frequencies: 0, 1/64, 2/64, 3/64 cycles per sample.
    # We'll implement a simple DFT in C as well.
    # For training, we use numpy.fft.rfft and take first 4 bins.
    fft = np.fft.rfft(x, n=64, axis=1)  # (n, 33) complex
    mag = np.abs(fft[:, :4])  # first 4 bins
    # spectral flatness = geometric mean / arithmetic mean
    geo = np.exp(np.log(mag + 1e-12).mean(axis=1))
    ari = mag.mean(axis=1)
    feats[:, 9] = geo / (ari + 1e-12)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    X_float = bytes_to_float(X_bytes)
    feats = extract_features(X_float)  # (n, 10)

    # Standardize features on training set
    f_mean = feats.mean(axis=0).astype(np.float32)
    f_std = feats.std(axis=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    feats_norm = (feats - f_mean) / f_std

    n, d = feats_norm.shape
    rng = np.random.default_rng(SEED)

    # Linear model: W (d, C), b (C)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, labels):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(labels)), labels] -= 1.0
        return (probs / len(labels)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = feats_norm[idx], y[idx]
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

    # Export weights file
    # Format: int32 magic, int32 d, int32 C, float32 f_mean[d], float32 f_std[d], float32 W[d*C], float32 b[C]
    out = struct.pack("<3i", MAGIC, d, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* tsfeat inference: ./infer weights.bin in.rec N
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

/* compute 10 features from 64 uint8 bytes */
static void compute_features(const unsigned char *bytes, float *feat, const float *f_mean, const float *f_std) {
    float x[64];
    for (int i = 0; i < 64; i++) {
        x[i] = (bytes[i] / 255.0f) * 8.0f - 4.0f;
    }
    // 0: mean
    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += x[i];
    feat[0] = sum / 64.0f;
    // 1: variance
    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = x[i] - feat[0];
        var += d * d;
    }
    feat[1] = var / 64.0f;
    // 2: range
    float minv = x[0], maxv = x[0];
    for (int i = 1; i < 64; i++) {
        if (x[i] < minv) minv = x[i];
        if (x[i] > maxv) maxv = x[i];
    }
    feat[2] = maxv - minv;
    // 3: max absolute
    float maxabs = 0.0f;
    for (int i = 0; i < 64; i++) {
        float a = fabsf(x[i]);
        if (a > maxabs) maxabs = a;
    }
    feat[3] = maxabs;
    // first differences
    float diff1[63];
    for (int i = 0; i < 63; i++) diff1[i] = x[i+1] - x[i];
    // 4: mean abs first diff
    float sum_abs_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) sum_abs_diff1 += fabsf(diff1[i]);
    feat[4] = sum_abs_diff1 / 63.0f;
    // 5: max abs first diff
    float max_abs_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float a = fabsf(diff1[i]);
        if (a > max_abs_diff1) max_abs_diff1 = a;
    }
    feat[5] = max_abs_diff1;
    // second differences
    float diff2[62];
    for (int i = 0; i < 62; i++) diff2[i] = diff1[i+1] - diff1[i];
    // 6: mean abs second diff
    float sum_abs_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) sum_abs_diff2 += fabsf(diff2[i]);
    feat[6] = sum_abs_diff2 / 62.0f;
    // 7: lag-1 autocorrelation
    float sum_lag = 0.0f, sum_curr = 0.0f;
    for (int i = 0; i < 63; i++) {
        sum_lag += x[i];
        sum_curr += x[i+1];
    }
    float mean_lag = sum_lag / 63.0f;
    float mean_curr = sum_curr / 63.0f;
    float cov = 0.0f, var_lag = 0.0f, var_curr = 0.0f;
    for (int i = 0; i < 63; i++) {
        float dl = x[i] - mean_lag;
        float dc = x[i+1] - mean_curr;
        cov += dl * dc;
        var_lag += dl * dl;
        var_curr += dc * dc;
    }
    cov /= 63.0f;
    var_lag /= 63.0f;
    var_curr /= 63.0f;
    feat[7] = cov / (sqrtf(var_lag * var_curr) + 1e-8f);
    // 8: zero-crossing rate of diff1
    int zc = 0;
    for (int i = 0; i < 62; i++) {
        if (diff1[i] * diff1[i+1] < 0) zc++;
    }
    feat[8] = zc / 62.0f;
    // 9: spectral flatness via 4-bin DFT magnitude (real FFT bins 0,1,2,3)
    // Compute DFT at k=0,1,2,3 for 64 samples.
    // Real DFT: X[k] = sum_{n=0}^{63} x[n] * exp(-2*pi*i*k*n/64)
    // We only need magnitude of first 4 bins.
    float mag[4] = {0};
    for (int k = 0; k < 4; k++) {
        float re = 0.0f, im = 0.0f;
        for (int n = 0; n < 64; n++) {
            float angle = -2.0f * M_PI * k * n / 64.0f;
            re += x[n] * cosf(angle);
            im += x[n] * sinf(angle);
        }
        mag[k] = sqrtf(re*re + im*im);
    }
    // geometric mean / arithmetic mean
    float log_sum = 0.0f, ari_sum = 0.0f;
    for (int k = 0; k < 4; k++) {
        log_sum += logf(mag[k] + 1e-12f);
        ari_sum += mag[k];
    }
    float geo = expf(log_sum / 4.0f);
    float ari = ari_sum / 4.0f;
    feat[9] = geo / (ari + 1e-12f);

    // Standardize
    for (int i = 0; i < 10; i++) {
        feat[i] = (feat[i] - f_mean[i]) / f_std[i];
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x5453464C) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != 10 || C != 2) { fprintf(stderr, "bad dimensions\n"); return 3; }
    // expected size: 12 + 4*d + 4*d + 4*d*C + 4*C
    long expected = 12 + 4L*d + 4L*d + 4L*d*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *f_mean = (const float *)(hd + 3);
    const float *f_std = f_mean + d;
    const float *W = f_std + d;
    const float *b = W + d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat, f_mean, f_std);
        // linear classification
        scores[0] = b[0];
        scores[1] = b[1];
        for (int j = 0; j < d; j++) {
            scores[0] += feat[j] * W[j * C + 0];
            scores[1] += feat[j] * W[j * C + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```