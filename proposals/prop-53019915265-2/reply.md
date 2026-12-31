```hypothesis
Family: anomlp (anomaly MLP on hand-crafted features). 
Why: The anomaly types (spike, level shift, frequency change) manifest in statistical and spectral features. A small MLP on 26 hand-crafted features (time-domain statistics, difference statistics, DFT magnitudes, autocorrelations) captures these patterns with few parameters. Inference is fast: feature extraction is O(L^2) for DFT (L=64) and MLP is two small matrix multiplies. This should beat label-linear (0.9695) and approach the best featlog (0.9795) or anofeat (0.9815) with lower cost than CNN/TCN.
Failure: If feature engineering misses critical patterns or MLP overfits the small training set, accuracy may not exceed label-linear.
```

```python
import json
import math
import struct
import sys

import numpy as np

# Fixed hyperparameters
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
HIDDEN = 32

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(x_bytes):
    """x_bytes: 1D uint8 array of length 64. Returns float32 feature vector."""
    x = x_bytes.astype(np.float32)
    # Basic stats
    mean = x.mean()
    std = x.std()
    min_val = x.min()
    max_val = x.max()
    median = np.median(x)
    # First differences
    diff = x[1:] - x[:-1]  # 63
    mean_abs_diff = np.mean(np.abs(diff))
    std_diff = diff.std()
    max_diff = diff.max()
    # Second differences
    diff2 = diff[1:] - diff[:-1]  # 62
    mean_abs_diff2 = np.mean(np.abs(diff2))
    std_diff2 = diff2.std()
    max_diff2 = diff2.max()
    # Zero crossings of diff
    zero_cross = np.sum(diff[1:] * diff[:-1] < 0)
    # DFT magnitudes for k=1..10
    n = len(x)
    k_vals = np.arange(1, 11)
    n_arr = np.arange(n)
    dft_mags = []
    for k in k_vals:
        cos = np.cos(2 * np.pi * k * n_arr / n)
        sin = np.sin(2 * np.pi * k * n_arr / n)
        real = np.dot(x, cos)
        imag = -np.dot(x, sin)
        mag = np.sqrt(real*real + imag*imag)
        dft_mags.append(mag)
    # Autocorrelation at lag 1 and 2
    x_centered = x - mean
    var = np.sum(x_centered**2)
    if var == 0:
        ac1 = ac2 = 0.0
    else:
        ac1 = np.sum(x_centered[:-1] * x_centered[1:]) / var
        ac2 = np.sum(x_centered[:-2] * x_centered[2:]) / var
    # Assemble features
    feats = np.array([
        mean, std, min_val, max_val, median,
        mean_abs_diff, std_diff, max_diff,
        mean_abs_diff2, std_diff2, max_diff2,
        zero_cross,
        *dft_mags,
        ac1, ac2
    ], dtype=np.float32)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    train_in = sys.argv[2]
    train_key = sys.argv[3]
    weights_out = sys.argv[4]

    # Load data
    X_bytes = records(train_in)
    y_bytes = records(train_key)
    n = len(X_bytes)
    assert n == len(y_bytes)
    d = card["input"]["bytes"]
    assert d == 64
    C = card["classes"]
    assert C == 2

    # Compute features for all training samples
    F = 26  # number of features
    X_feats = np.zeros((n, F), dtype=np.float32)
    for i in range(n):
        X_feats[i] = compute_features(np.frombuffer(X_bytes[i], dtype=np.uint8))
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)

    # Normalize features (using training set statistics)
    feat_mean = X_feats.mean(axis=0)
    feat_std = X_feats.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    X_norm = (X_feats - feat_mean) / feat_std

    # MLP initialization
    rng = np.random.default_rng(SEED)
    # He initialization for ReLU
    W1 = rng.normal(0, np.sqrt(2.0 / F), size=(F, HIDDEN)).astype(np.float32)
    b1 = np.zeros(HIDDEN, dtype=np.float32)
    W2 = rng.normal(0, np.sqrt(2.0 / HIDDEN), size=(HIDDEN, C)).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    params = [W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def softmax_cross_entropy_grad(logits, labels):
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(labels)), labels] -= 1.0
        return probs / len(labels)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X_norm[idx]
            y_batch = y[idx]

            # Forward
            h = x_batch @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2

            # Loss gradient
            grad_logits = softmax_cross_entropy_grad(logits, y_batch)

            # Backward
            grad_W2 = h_relu.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_h_relu = grad_logits @ W2.T
            grad_h = grad_h_relu * (h > 0)
            grad_W1 = x_batch.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)

            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    # Format: magic, version, F, HIDDEN, C, feat_mean[F], feat_std[F], W1[F*H], b1[H], W2[H*C], b2[C]
    magic = 0x414E4F4D  # "ANOM"
    version = 1
    out = struct.pack("<iiiii", magic, version, F, HIDDEN, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()

    with open(weights_out, "wb") as f:
        f.write(out)

if __name__ == "__main__":
    main()
```

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define PI 3.14159265358979323846f

static float *read_weights(const char *path, long *size) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(3); }
    fseek(f, 0, SEEK_END);
    *size = ftell(f);
    fseek(f, 0, SEEK_SET);
    float *buf = (float *)malloc(*size);
    if (fread(buf, 1, *size, f) != (size_t)*size) {
        fprintf(stderr, "short read %s\n", path);
        exit(3);
    }
    fclose(f);
    return buf;
}

static unsigned char *read_records(const char *path, long *size) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); exit(3); }
    fseek(f, 0, SEEK_END);
    *size = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *buf = (unsigned char *)malloc(*size ? *size : 1);
    if (fread(buf, 1, *size, f) != (size_t)*size) {
        fprintf(stderr, "short read %s\n", path);
        exit(3);
    }
    fclose(f);
    return buf;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | (buf[*pos+1] << 8) | (buf[*pos+2] << 16) | ((uint32_t)buf[*pos+3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, (k>>8) & 255, (k>>16) & 255, (k>>24) & 255};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

static void sort_float(float *a, int n) {
    for (int i = 1; i < n; i++) {
        float key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) {
            a[j+1] = a[j];
            j--;
        }
        a[j+1] = key;
    }
}

static void compute_features(const unsigned char *x_bytes, float *feats) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (float)x_bytes[i];

    float sum = 0.0f, sum_sq = 0.0f;
    float min_val = x[0], max_val = x[0];
    for (int i = 0; i < 64; i++) {
        sum += x[i];
        sum_sq += x[i] * x[i];
        if (x[i] < min_val) min_val = x[i];
        if (x[i] > max_val) max_val = x[i];
    }
    float mean = sum / 64.0f;
    float variance = sum_sq / 64.0f - mean * mean;
    float std = sqrtf(variance > 0 ? variance : 0);

    float sorted[64];
    memcpy(sorted, x, 64 * sizeof(float));
    sort_float(sorted, 64);
    float median = (sorted[31] + sorted[32]) * 0.5f;

    float diff[63];
    for (int i = 0; i < 63; i++) diff[i] = x[i+1] - x[i];
    float sum_abs_diff = 0.0f, sum_diff = 0.0f, sum_sq_diff = 0.0f;
    float max_diff = diff[0];
    for (int i = 0; i < 63; i++) {
        sum_abs_diff += fabsf(diff[i]);
        sum_diff += diff[i];
        sum_sq_diff += diff[i] * diff[i];
        if (diff[i] > max_diff) max_diff = diff[i];
    }
    float mean_abs_diff = sum_abs_diff / 63.0f;
    float mean_diff = sum_diff / 63.0f;
    float var_diff = sum_sq_diff / 63.0f - mean_diff * mean_diff;
    float std_diff = sqrtf(var_diff > 0 ? var_diff : 0);

    float diff2[62];
    for (int i = 0; i < 62; i++) diff2[i] = diff[i+1] - diff[i];
    float sum_abs_diff2 = 0.0f, sum_diff2 = 0.0f, sum_sq_diff2 = 0.0f;
    float max_diff2 = diff2[0];
    for (int i = 0; i < 62; i++) {
        sum_abs_diff2 += fabsf(diff2[i]);
        sum_diff2 += diff2[i];
        sum_sq_diff2 += diff2[i] * diff2[i];
        if (diff2[i] > max_diff2) max_diff2 = diff2[i];
    }
    float mean_abs_diff2 = sum_abs_diff2 / 62.0f;
    float mean_diff2 = sum_diff2 / 62.0f;
    float var_diff2 = sum_sq_diff2 / 62.0f - mean_diff2 * mean_diff2;
    float std_diff2 = sqrtf(var_diff2 > 0 ? var_diff2 : 0);

    int zero_cross = 0;
    for (int i = 1; i < 63; i++) {
        if (diff[i] * diff[i-1] < 0) zero_cross++;
    }

    float dft_mags[10];
    for (int k = 1; k <= 10; k++) {
        float real = 0.0f, imag = 0.0f;
        for (int n = 0; n < 64; n++) {
            float angle = 2.0f * PI * k * n / 64.0f;
            real += x[n] * cosf(angle);
            imag -= x[n] * sinf(angle);
        }
        dft_mags[k-1] = sqrtf(real*real + imag*imag);
    }

    float x_centered[64];
    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        x_centered[i] = x[i] - mean;
        var += x_centered[i] * x_centered[i];
    }
    float ac1 = 0.0f, ac2 = 0.0f;
    if (var > 0) {
        for (int i = 0; i < 63; i++) ac1 += x_centered[i] * x_centered[i+1];
        for (int i = 0; i < 62; i++) ac2 += x_centered[i] * x_centered[i+2];
        ac1 /= var;
        ac2 /= var;
    }

    int idx = 0;
    feats[idx++] = mean;
    feats[idx++] = std;
    feats[idx++] = min_val;
    feats[idx++] = max_val;
    feats[idx++] = median;
    feats[idx++] = mean_abs_diff;
    feats[idx++] = std_diff;
    feats[idx++] = max_diff;
    feats[idx++] = mean_abs_diff2;
    feats[idx++] = std_diff2;
    feats[idx++] = max_diff2;
    feats[idx++] = (float)zero_cross;
    for (int k = 0; k < 10; k++) feats[idx++] = dft_mags[k];
    feats[idx++] = ac1;
    feats[idx++] = ac2;
}

int main(int argc, char **argv) {
    if (argc != 4) {
        fprintf(stderr, "usage: infer weights.bin in.rec N\n");
        return 2;
    }
    long weights_size;
    float *weights = read_weights(argv[1], &weights_size);
    int32_t *hdr = (int32_t *)weights;
    if (weights_size < 20 || hdr[0] != 0x414E4F4D || hdr[1] != 1) {
        fprintf(stderr, "bad weights header\n");
        return 3;
    }
    int F = hdr[2];
    int H = hdr[3];
    int C = hdr[4];
    if (F != 26 || C != 2) {
        fprintf(stderr, "unexpected feature dim or classes\n");
        return 3;
    }
    float *ptr = (float *)(hdr + 5);
    float *feat_mean = ptr; ptr += F;
    float *feat_std = ptr; ptr += F;
    float *W1 = ptr; ptr += F * H;
    float *b1 = ptr; ptr += H;
    float *W2 = ptr; ptr += H * C;
    float *b2 = ptr; ptr += C;
    if ((char *)ptr - (char *)weights != weights_size) {
        fprintf(stderr, "weights size mismatch\n");
        return 3;
    }

    long data_size;
    unsigned char *data = read_records(argv[2], &data_size);
    long N = atol(argv[3]);
    long pos = 0;

    float *features = (float *)malloc(F * sizeof(float));
    float *hidden = (float *)malloc(H * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *rec = next_rec(data, data_size, &pos, &k);
        if (k != 64) {
            fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k);
            return 3;
        }
        compute_features(rec, features);
        for (int j = 0; j < F; j++) {
            features[j] = (features[j] - feat_mean[j]) / feat_std[j];
        }
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int f = 0; f < F; f++) {
                sum += features[f] * W1[f * H + h];
            }
            hidden[h] = sum > 0 ? sum : 0;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W2[h * C + c];
            }
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = c;
        }
        put_rec(stdout, &best, 1);
    }

    free(features);
    free(hidden);
    free(logits);
    free(data);
    free(weights);
    return 0;
}
```