```hypothesis
Family: feat-stat (statistical feature extractor + tiny MLP). The 64-sample quantized sinusoids with rare spikes, level shifts, or frequency changes are well characterized by a handful of robust statistics (mean, std, max abs diff, zero-crossing rate, half-window mean diff, autocorrelation at lag 1, skewness, kurtosis, range, median). A 2-layer MLP (16 hidden ReLU units) on these 14 features should detect anomalies accurately with very low inference cost (microseconds, few thousand instructions). If dev accuracy is below 0.98 or instructions per item exceed 10k, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
HIDDEN = 16
MAX_EPOCHS = 100

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def compute_features(x):  # x: uint8 array of length 64
    xf = x.astype(np.float32)
    mean = xf.mean()
    std = xf.std()
    maxv = xf.max()
    minv = xf.min()
    diff = np.abs(xf[1:] - xf[:-1])
    max_abs_diff = diff.max()
    mean_abs_diff = diff.mean()
    d = xf[1:] - xf[:-1]
    zc = np.sum((d[:-1] * d[1:]) < 0)
    zero_cross = zc / 63.0
    half_mean_diff = xf[:32].mean() - xf[32:].mean()
    half_std_diff = xf[:32].std() - xf[32:].std()
    x1 = xf[:-1]
    x2 = xf[1:]
    corr_matrix = np.corrcoef(x1, x2)
    if corr_matrix.shape == (2,2):
        autocorr = corr_matrix[0,1]
    else:
        autocorr = 0.0
    if np.isnan(autocorr):
        autocorr = 0.0
    skew = ((xf - mean)**3).mean() / (std**3 + 1e-8)
    kurt = ((xf - mean)**4).mean() / (std**4 + 1e-8) - 3.0
    rangev = maxv - minv
    median = np.median(xf)
    return np.array([mean, std, maxv, minv, max_abs_diff, mean_abs_diff,
                     zero_cross, half_mean_diff, half_std_diff, autocorr,
                     skew, kurt, rangev, median], dtype=np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    train_in = sys.argv[2]
    train_key = sys.argv[3]
    weights_path = sys.argv[4]

    X_bytes = records(train_in)
    y = np.array([r[0] for r in records(train_key)], dtype=np.int64)
    n = len(X_bytes)
    d = card["input"]["bytes"]  # 64

    features = np.zeros((n, 14), dtype=np.float32)
    for i in range(n):
        x = np.frombuffer(X_bytes[i], dtype=np.uint8)
        features[i] = compute_features(x)

    feat_mean = features.mean(axis=0)
    feat_std = features.std(axis=0) + 1e-8
    features = (features - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    C = card["classes"]
    W1 = (rng.uniform(-1, 1, (HIDDEN, 14)) * math.sqrt(6.0 / 14)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (C, HIDDEN)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, y_idx):
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = features[idx]
            y_batch = y[idx]
            h = x_batch @ W1.T + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2.T + b2
            g = softmax_grad(logits, y_batch)
            grad_W2 = g.T @ h_relu + L2 * W2
            grad_b2 = g.sum(axis=0)
            grad_h_relu = g @ W2
            grad_h = grad_h_relu * (h > 0)
            grad_W1 = grad_h.T @ x_batch + L2 * W1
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

    magic = 0x46454154  # "FEAT"
    num_features = 14
    hidden_size = HIDDEN
    output_size = C
    with open(weights_path, "wb") as f:
        f.write(struct.pack("<4i", magic, num_features, hidden_size, output_size))
        f.write(feat_mean.astype("<f4").tobytes())
        f.write(feat_std.astype("<f4").tobytes())
        f.write(W1.astype("<f4").tobytes())
        f.write(b1.astype("<f4").tobytes())
        f.write(W2.astype("<f4").tobytes())
        f.write(b2.astype("<f4").tobytes())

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

static void compute_features(const unsigned char *x, float *feat) {
    double xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (double)x[i];
    double mean = 0.0;
    for (int i = 0; i < 64; i++) mean += xf[i];
    mean /= 64.0;
    double var = 0.0;
    for (int i = 0; i < 64; i++) { double d = xf[i] - mean; var += d*d; }
    var /= 64.0;
    double std = sqrt(var);
    double maxv = xf[0], minv = xf[0];
    for (int i = 1; i < 64; i++) { if (xf[i] > maxv) maxv = xf[i]; if (xf[i] < minv) minv = xf[i]; }
    double max_abs_diff = 0.0, mean_abs_diff = 0.0;
    double d1[63];
    for (int i = 0; i < 63; i++) {
        double diff = xf[i+1] - xf[i];
        d1[i] = diff;
        double ad = diff >= 0 ? diff : -diff;
        if (ad > max_abs_diff) max_abs_diff = ad;
        mean_abs_diff += ad;
    }
    mean_abs_diff /= 63.0;
    int zc = 0;
    for (int i = 0; i < 62; i++) if (d1[i] * d1[i+1] < 0) zc++;
    double zero_cross = (double)zc / 63.0;
    double mean_first = 0.0, mean_second = 0.0;
    for (int i = 0; i < 32; i++) mean_first += xf[i];
    for (int i = 32; i < 64; i++) mean_second += xf[i];
    mean_first /= 32.0; mean_second /= 32.0;
    double half_mean_diff = mean_first - mean_second;
    double var_first = 0.0, var_second = 0.0;
    for (int i = 0; i < 32; i++) { double d = xf[i] - mean_first; var_first += d*d; }
    for (int i = 32; i < 64; i++) { double d = xf[i] - mean_second; var_second += d*d; }
    var_first /= 32.0; var_second /= 32.0;
    double half_std_diff = sqrt(var_first) - sqrt(var_second);
    double mean_x1 = 0.0, mean_x2 = 0.0;
    for (int i = 0; i < 63; i++) { mean_x1 += xf[i]; mean_x2 += xf[i+1]; }
    mean_x1 /= 63.0; mean_x2 /= 63.0;
    double cov = 0.0, var_x1 = 0.0, var_x2 = 0.0;
    for (int i = 0; i < 63; i++) {
        double d1 = xf[i] - mean_x1;
        double d2 = xf[i+1] - mean_x2;
        cov += d1 * d2;
        var_x1 += d1*d1;
        var_x2 += d2*d2;
    }
    double autocorr = 0.0;
    if (var_x1 > 0 && var_x2 > 0) autocorr = cov / sqrt(var_x1 * var_x2);
    double skew_num = 0.0, kurt_num = 0.0;
    for (int i = 0; i < 64; i++) {
        double d = xf[i] - mean;
        double d2 = d*d;
        skew_num += d2 * d;
        kurt_num += d2 * d2;
    }
    skew_num /= 64.0;
    kurt_num /= 64.0;
    double skew = (std > 0) ? skew_num / (std*std*std) : 0.0;
    double kurt = (std > 0) ? kurt_num / (std*std*std*std) - 3.0 : 0.0;
    double rangev = maxv - minv;
    double sorted[64];
    memcpy(sorted, xf, 64*sizeof(double));
    for (int i = 1; i < 64; i++) {
        double key = sorted[i];
        int j = i - 1;
        while (j >= 0 && sorted[j] > key) { sorted[j+1] = sorted[j]; j--; }
        sorted[j+1] = key;
    }
    double median = (sorted[31] + sorted[32]) * 0.5;
    feat[0] = (float)mean;
    feat[1] = (float)std;
    feat[2] = (float)maxv;
    feat[3] = (float)minv;
    feat[4] = (float)max_abs_diff;
    feat[5] = (float)mean_abs_diff;
    feat[6] = (float)zero_cross;
    feat[7] = (float)half_mean_diff;
    feat[8] = (float)half_std_diff;
    feat[9] = (float)autocorr;
    feat[10] = (float)skew;
    feat[11] = (float)kurt;
    feat[12] = (float)rangev;
    feat[13] = (float)median;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights\n"); return 3; }
    int num_features = hd[1], hidden_size = hd[2], output_size = hd[3];
    if (num_features != 14 || hidden_size != 16 || output_size != 2) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    long expected = 16 + 4L * (num_features + num_features + (long)hidden_size * num_features + hidden_size + (long)output_size * hidden_size + output_size);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std = feat_mean + num_features;
    const float *W1 = feat_std + num_features;
    const float *b1 = W1 + (long)hidden_size * num_features;
    const float *W2 = b1 + hidden_size;
    const float *b2 = W2 + (long)output_size * hidden_size;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *features = malloc(sizeof(float) * num_features);
    float *hidden = malloc(sizeof(float) * hidden_size);
    float *logits = malloc(sizeof(float) * output_size);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, features);
        for (int j = 0; j < num_features; j++) {
            features[j] = (features[j] - feat_mean[j]) / feat_std[j];
        }
        for (int h = 0; h < hidden_size; h++) {
            double sum = b1[h];
            for (int j = 0; j < num_features; j++) sum += features[j] * W1[(long)h * num_features + j];
            hidden[h] = (float)(sum > 0 ? sum : 0);
        }
        for (int c = 0; c < output_size; c++) {
            double sum = b2[c];
            for (int h = 0; h < hidden_size; h++) sum += hidden[h] * W2[(long)c * hidden_size + h];
            logits[c] = (float)sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < output_size; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```