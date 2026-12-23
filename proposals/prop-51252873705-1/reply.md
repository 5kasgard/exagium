```hypothesis
Family: label-stat (statistical features + small MLP). The 64-byte windows are quantized noisy sinusoids; anomalies (spike, level shift, frequency change) manifest as distinct changes in moment, autocorrelation, and robust statistics. A fixed set of 16 handcrafted features (mean, std, min, max, median, skew, kurtosis, autocorr lags 1-2, spike count, mean absolute deviation, total variation, diff energy, IQR, range, mean abs diff) captures these effects. A 16-hidden-unit MLP on standardized features should exceed linear per-byte models on dev accuracy while adding only ~1368 bytes of weights and ~2000 FLOPs/item. Failure: if feature distribution shifts between train/dev or if quantization destroys discriminative information, accuracy will not beat label-linear.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
H = 16
N_FEAT = 16
MAGIC = 0x53544154  # 'STAT'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(x):  # x: uint8 array length 64
    x = x.astype(np.float32)
    n = 64
    mean = x.mean()
    std = x.std()  # ddof=0
    min_val = x.min()
    max_val = x.max()
    sorted_x = np.sort(x)
    # median (linear interpolation)
    idx_med = 0.5 * (n - 1)
    i1 = int(np.floor(idx_med))
    i2 = int(np.ceil(idx_med))
    if i1 == i2:
        median = sorted_x[i1]
    else:
        median = sorted_x[i1] + (sorted_x[i2] - sorted_x[i1]) * (idx_med - i1)
    # skewness and kurtosis
    centered = x - mean
    m3 = (centered**3).mean()
    m4 = (centered**4).mean()
    skew = m3 / (std**3 + 1e-8)
    kurt = m4 / (std**4 + 1e-8) - 3.0
    # autocorr lag 1 and 2
    if n > 1:
        ac1 = (centered[:-1] * centered[1:]).sum() / (centered**2).sum()
    else:
        ac1 = 0.0
    if n > 2:
        ac2 = (centered[:-2] * centered[2:]).sum() / (centered**2).sum()
    else:
        ac2 = 0.0
    # spike count
    spike_thresh = mean + 3*std
    spike_count = (x > spike_thresh).sum()
    # mean absolute deviation from median
    mad = np.mean(np.abs(x - median))
    # total variation
    tv = np.abs(np.diff(x)).sum()
    # diff energy
    diff = np.diff(x)
    diff_energy = (diff**2).sum()
    # iqr
    idx_q25 = 0.25 * (n - 1)
    i1 = int(np.floor(idx_q25))
    i2 = int(np.ceil(idx_q25))
    if i1 == i2:
        q25 = sorted_x[i1]
    else:
        q25 = sorted_x[i1] + (sorted_x[i2] - sorted_x[i1]) * (idx_q25 - i1)
    idx_q75 = 0.75 * (n - 1)
    i1 = int(np.floor(idx_q75))
    i2 = int(np.ceil(idx_q75))
    if i1 == i2:
        q75 = sorted_x[i1]
    else:
        q75 = sorted_x[i1] + (sorted_x[i2] - sorted_x[i1]) * (idx_q75 - i1)
    iqr = q75 - q25
    # range
    range_val = max_val - min_val
    # mean abs diff
    mean_abs_diff = tv / (n-1) if n>1 else 0.0
    feats = np.array([mean, std, min_val, max_val, median, skew, kurt, ac1, ac2,
                      spike_count, mad, tv, diff_energy, iqr, range_val, mean_abs_diff], dtype=np.float32)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    train_in = sys.argv[2]
    train_key = sys.argv[3]
    weights_path = sys.argv[4]

    X_bytes = np.frombuffer(b"".join(records(train_in)), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(train_key)], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # Compute features
    feat_list = []
    for i in range(n):
        feat_list.append(compute_features(X_bytes[i]))
    X = np.stack(feat_list)  # (n, N_FEAT)

    # Standardize features
    feat_mean = X.mean(axis=0).astype(np.float32)
    feat_std = X.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    X = (X - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    # MLP: input N_FEAT, hidden H, output C
    W1 = (rng.uniform(-1, 1, (N_FEAT, H)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            # forward
            h = x_batch @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            # softmax and gradient
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(y_batch)), y_batch] -= 1.0
            grad_logits = (probs / len(y_batch)).astype(np.float32)
            # backprop
            grad_W2 = h_relu.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_h = grad_logits @ W2.T
            grad_h[h <= 0] = 0.0
            grad_W1 = x_batch.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    out = struct.pack("<4i", MAGIC, N_FEAT, H, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(weights_path, "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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

static int cmp_float(const void *a, const void *b) {
    float fa = *(const float*)a;
    float fb = *(const float*)b;
    return (fa > fb) - (fa < fb);
}

static float percentile(const float *sorted, int n, float p) {
    float idx = p * (n - 1);
    int i1 = (int)floorf(idx);
    int i2 = (int)ceilf(idx);
    if (i1 == i2) return sorted[i1];
    return sorted[i1] + (sorted[i2] - sorted[i1]) * (idx - i1);
}

static void compute_features(const unsigned char *x, float *feat) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];

    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += xf[i];
    mean /= 64.0f;

    float std = 0.0f, min_val = xf[0], max_val = xf[0];
    for (int i = 0; i < 64; i++) {
        float d = xf[i] - mean;
        std += d * d;
        if (xf[i] < min_val) min_val = xf[i];
        if (xf[i] > max_val) max_val = xf[i];
    }
    std = sqrtf(std / 64.0f);
    if (std == 0.0f) std = 1.0f;

    float sorted[64];
    memcpy(sorted, xf, 64 * sizeof(float));
    qsort(sorted, 64, sizeof(float), cmp_float);

    float median = percentile(sorted, 64, 0.5f);

    float m3 = 0.0f, m4 = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = xf[i] - mean;
        float d2 = d * d;
        m3 += d * d2;
        m4 += d2 * d2;
    }
    m3 /= 64.0f;
    m4 /= 64.0f;
    float skew = m3 / (std * std * std + 1e-8f);
    float kurt = m4 / (std * std * std * std + 1e-8f) - 3.0f;

    float ac1 = 0.0f, ac2 = 0.0f;
    float var_sum = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = xf[i] - mean;
        var_sum += d * d;
    }
    if (var_sum > 0) {
        float num1 = 0.0f;
        for (int i = 0; i < 63; i++) num1 += (xf[i] - mean) * (xf[i+1] - mean);
        ac1 = num1 / var_sum;
        float num2 = 0.0f;
        for (int i = 0; i < 62; i++) num2 += (xf[i] - mean) * (xf[i+2] - mean);
        ac2 = num2 / var_sum;
    }

    float spike_thresh = mean + 3.0f * std;
    int spike_count = 0;
    for (int i = 0; i < 64; i++) if (xf[i] > spike_thresh) spike_count++;

    float mad = 0.0f;
    for (int i = 0; i < 64; i++) mad += fabsf(xf[i] - median);
    mad /= 64.0f;

    float tv = 0.0f, diff_energy = 0.0f;
    for (int i = 1; i < 64; i++) {
        float diff = xf[i] - xf[i-1];
        tv += fabsf(diff);
        diff_energy += diff * diff;
    }

    float q25 = percentile(sorted, 64, 0.25f);
    float q75 = percentile(sorted, 64, 0.75f);
    float iqr = q75 - q25;

    float range_val = max_val - min_val;
    float mean_abs_diff = tv / 63.0f;

    feat[0] = mean;
    feat[1] = std;
    feat[2] = min_val;
    feat[3] = max_val;
    feat[4] = median;
    feat[5] = skew;
    feat[6] = kurt;
    feat[7] = ac1;
    feat[8] = ac2;
    feat[9] = (float)spike_count;
    feat[10] = mad;
    feat[11] = tv;
    feat[12] = diff_energy;
    feat[13] = iqr;
    feat[14] = range_val;
    feat[15] = mean_abs_diff;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 16 || hd[0] != 0x53544154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], H = hd[2], C = hd[3];
    if (n_feat != 16 || H != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 16*4*2 + 16*16*4 + 16*4 + 16*2*4 + 2*4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std = feat_mean + 16;
    const float *W1 = feat_std + 16;
    const float *b1 = W1 + 16*16;
    const float *W2 = b1 + 16;
    const float *b2 = W2 + 16*2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16];
    float hidden[16];
    float logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < 16; j++) feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        for (int h = 0; h < 16; h++) {
            float sum = b1[h];
            for (int j = 0; j < 16; j++) sum += feat[j] * W1[j * 16 + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        for (int c = 0; c < 2; c++) {
            float sum = b2[c];
            for (int h = 0; h < 16; h++) sum += hidden[h] * W2[h * 2 + c];
            logits[c] = sum;
        }
        out_byte = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```