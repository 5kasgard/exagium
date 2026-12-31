```hypothesis
Family: label-temporal. It computes 12 handcrafted temporal features (mean, std, first/second differences, autocorrelation, outlier fraction) from the 64-sample window, normalizes them, and trains a logistic regression. This captures the spike, level-shift, and frequency-change anomalies better than per-position independent bytes. If dev accuracy does not exceed label-linear, the features are insufficient and we would need learned temporal filters.
```

```python
"""label-temporal: temporal features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEATS = 12
N_CLASSES = 2
MAGIC = 0x54454D50  # "TEMP"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def bytes_to_float(x_uint8):
    # x_uint8 shape (n, 64), values 0..255
    # conversion per card: (x+4)/8*255 rounded and clipped to 0..255
    # inverse: (byte/255)*8 - 4
    return (x_uint8.astype(np.float32) / 255.0) * 8.0 - 4.0


def compute_features(X_float):
    # X_float: (n, 64)
    n = X_float.shape[0]
    feats = np.zeros((n, N_FEATS), dtype=np.float32)
    for i in range(n):
        x = X_float[i]
        # 0: mean
        mean = x.mean()
        feats[i, 0] = mean
        # 1: std
        std = x.std()
        feats[i, 1] = std
        # first differences
        diff = x[1:] - x[:-1]  # length 63
        # 2: mean diff
        feats[i, 2] = diff.mean()
        # 3: std diff
        feats[i, 3] = diff.std()
        # 4: max diff
        feats[i, 4] = diff.max()
        # 5: min diff
        feats[i, 5] = diff.min()
        # 6: mean abs diff
        feats[i, 6] = np.abs(diff).mean()
        # 7: max abs diff
        feats[i, 7] = np.abs(diff).max()
        # second differences
        diff2 = x[2:] - 2*x[1:-1] + x[:-2]  # length 62
        # 8: mean 2nd diff
        feats[i, 8] = diff2.mean()
        # 9: std 2nd diff
        feats[i, 9] = diff2.std()
        # 10: autocorrelation lag 1
        if std > 1e-8:
            x_centered = x - mean
            ac = np.sum(x_centered[:-1] * x_centered[1:]) / (63 * std * std)
        else:
            ac = 0.0
        feats[i, 10] = ac
        # 11: outlier fraction (mean + 2*std)
        if std > 1e-8:
            outliers = np.sum(x > mean + 2*std)
        else:
            outliers = 0
        feats[i, 11] = outliers / 64.0
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    # read train.in
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    # read train.key
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64
    # convert to float
    X_float = bytes_to_float(X_bytes)
    # compute features
    feats = compute_features(X_float)
    # normalize features using training statistics
    feat_mean = feats.mean(axis=0)
    feat_std = feats.std(axis=0) + 1e-8
    feats_norm = (feats - feat_mean) / feat_std
    # train logistic regression with Adam
    rng = np.random.default_rng(SEED)
    # weights: (N_FEATS, N_CLASSES), biases: (N_CLASSES,)
    W = (rng.uniform(-1, 1, (N_FEATS, N_CLASSES)) * math.sqrt(6.0 / N_FEATS)).astype(np.float32)
    b = np.zeros(N_CLASSES, dtype=np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = feats_norm[idx], y[idx]
            # softmax gradient
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)
            # gradients
            grad_W = z.T @ grad_logits + L2 * W
            grad_b = grad_logits.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # write weights.bin
    # format: magic (i32), n_feats (i32), n_classes (i32),
    # feat_mean (f32 * n_feats), feat_std (f32 * n_feats),
    # W (f32 * n_feats * n_classes), b (f32 * n_classes)
    out = struct.pack("<3i", MAGIC, N_FEATS, N_CLASSES)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-temporal inference: ./infer weights.bin in.rec N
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

static void compute_features(const unsigned char *bytes, float *feats) {
    // convert bytes to float: (byte/255)*8 - 4
    float x[64];
    for (int i = 0; i < 64; i++) {
        x[i] = (bytes[i] / 255.0f) * 8.0f - 4.0f;
    }
    // 0: mean
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0f;
    feats[0] = mean;
    // 1: std
    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = x[i] - mean; var += d * d; }
    float std = sqrtf(var / 64.0f);
    feats[1] = std;
    // first differences
    float diff[63];
    for (int i = 0; i < 63; i++) diff[i] = x[i+1] - x[i];
    // 2: mean diff
    float mean_diff = 0.0f;
    for (int i = 0; i < 63; i++) mean_diff += diff[i];
    mean_diff /= 63.0f;
    feats[2] = mean_diff;
    // 3: std diff
    float var_diff = 0.0f;
    for (int i = 0; i < 63; i++) { float d = diff[i] - mean_diff; var_diff += d * d; }
    feats[3] = sqrtf(var_diff / 63.0f);
    // 4: max diff, 5: min diff
    float max_diff = diff[0], min_diff = diff[0];
    for (int i = 1; i < 63; i++) {
        if (diff[i] > max_diff) max_diff = diff[i];
        if (diff[i] < min_diff) min_diff = diff[i];
    }
    feats[4] = max_diff;
    feats[5] = min_diff;
    // 6: mean abs diff, 7: max abs diff
    float mean_abs_diff = 0.0f, max_abs_diff = 0.0f;
    for (int i = 0; i < 63; i++) {
        float ad = fabsf(diff[i]);
        mean_abs_diff += ad;
        if (ad > max_abs_diff) max_abs_diff = ad;
    }
    feats[6] = mean_abs_diff / 63.0f;
    feats[7] = max_abs_diff;
    // second differences
    float diff2[62];
    for (int i = 0; i < 62; i++) diff2[i] = x[i+2] - 2.0f*x[i+1] + x[i];
    // 8: mean 2nd diff
    float mean_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) mean_diff2 += diff2[i];
    mean_diff2 /= 62.0f;
    feats[8] = mean_diff2;
    // 9: std 2nd diff
    float var_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) { float d = diff2[i] - mean_diff2; var_diff2 += d * d; }
    feats[9] = sqrtf(var_diff2 / 62.0f);
    // 10: autocorrelation lag 1
    float ac = 0.0f;
    if (std > 1e-8f) {
        for (int i = 0; i < 63; i++) ac += (x[i] - mean) * (x[i+1] - mean);
        ac /= (63.0f * std * std);
    }
    feats[10] = ac;
    // 11: outlier fraction (mean + 2*std)
    int outliers = 0;
    if (std > 1e-8f) {
        float threshold = mean + 2.0f * std;
        for (int i = 0; i < 64; i++) if (x[i] > threshold) outliers++;
    }
    feats[11] = outliers / 64.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x54454D50) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feats = hd[1], n_classes = hd[2];
    if (n_feats != 12 || n_classes != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    // expected size: 12 + 4*12 + 4*12 + 4*12*2 + 4*2 = 12 + 48 + 48 + 96 + 8 = 212 bytes
    if (nw != 212) { fprintf(stderr, "bad weights size %ld != 212\n", nw); return 3; }
    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std = feat_mean + 12;
    const float *W = feat_std + 12;
    const float *b = W + 12 * 2;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[12], feats_norm[12], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feats);
        for (int j = 0; j < 12; j++) feats_norm[j] = (feats[j] - feat_mean[j]) / feat_std[j];
        for (int c = 0; c < 2; c++) {
            float sum = b[c];
            for (int j = 0; j < 12; j++) sum += feats_norm[j] * W[j * 2 + c];
            logits[c] = sum;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```