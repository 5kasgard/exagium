```hypothesis
Family: feat1d (16 hand-crafted 1D time-series features + 16-unit ReLU MLP). Anomalies (spikes, level shifts, frequency changes) are captured by statistical/spectral features (mean, std, diffs, autocorr, zero-crossings, spike counts, level-shift, energy ratio, DFT at k=1). The tiny MLP learns non-linear combinations; weights are ~1.4 KB vs ~1 MB for label-linear, so inference should be faster. If dev accuracy < 0.97 or instructions/item > 5000, the approach fails.
```
```python
import json, math, struct, sys

import numpy as np

N_FEATS, N_HIDDEN, N_CLASSES = 16, 16, 2
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(x_bytes):
    x = np.array([b - 127.5 for b in x_bytes], dtype=np.float32)
    n = 64
    mean = x.mean()
    std = x.std()
    xmin, xmax = x.min(), x.max()
    diff1 = np.abs(x[1:] - x[:-1])
    max_abs_diff1 = diff1.max()
    mean_abs_diff1 = diff1.mean()
    diff2 = np.abs(x[2:] - 2 * x[1:-1] + x[:-2])
    max_abs_diff2 = diff2.max()
    xc = x - mean
    denom = np.sum(xc * xc)
    if denom == 0:
        autocorr_1 = autocorr_2 = 0.0
    else:
        autocorr_1 = np.sum(xc[1:] * xc[:-1]) / denom
        autocorr_2 = np.sum(xc[2:] * xc[:-2]) / denom
    zero_crossings = np.sum((xc[1:] * xc[:-1]) < 0) / 63.0
    thresh_high = mean + 3 * std
    thresh_low = mean - 3 * std
    spike_high = np.sum(x > thresh_high) / n
    spike_low = np.sum(x < thresh_low) / n
    level_shift = x[32:].mean() - x[:32].mean()
    e1 = np.sum(x[:32] ** 2) / 32.0
    e2 = np.sum(x[32:] ** 2) / 32.0
    energy_ratio = e2 / (e1 + 1e-6)
    i_arr = np.arange(64, dtype=np.float32)
    cos1 = np.cos(2 * np.pi * i_arr / 64)
    sin1 = np.sin(2 * np.pi * i_arr / 64)
    fft_real_1 = np.sum(x * cos1) / 32.0
    fft_imag_1 = -np.sum(x * sin1) / 32.0
    return np.array([
        mean, std, xmin, xmax,
        max_abs_diff1, mean_abs_diff1, max_abs_diff2,
        autocorr_1, autocorr_2,
        zero_crossings,
        spike_high, spike_low,
        level_shift, energy_ratio,
        fft_real_1, fft_imag_1
    ], dtype=np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    train_in = records(sys.argv[2])
    train_key = records(sys.argv[3])
    assert len(train_in) == len(train_key)
    assert card["input"]["bytes"] == 64
    for r in train_in:
        assert len(r) == 64

    X = np.array([extract_features(r) for r in train_in], dtype=np.float32)
    y = np.array([r[0] for r in train_key], dtype=np.int64)
    N = X.shape[0]

    feat_mean = X.mean(axis=0)
    feat_std = X.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    X_norm = (X - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    W1 = (rng.normal(0, np.sqrt(2.0 / N_FEATS), (N_FEATS, N_HIDDEN))).astype(np.float32)
    b1 = np.zeros(N_HIDDEN, dtype=np.float32)
    W2 = (rng.normal(0, np.sqrt(2.0 / N_HIDDEN), (N_HIDDEN, N_CLASSES))).astype(np.float32)
    b2 = np.zeros(N_CLASSES, dtype=np.float32)

    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, y_idx):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_idx] -= 1.0
        return probs / B

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / N))
    for _ in range(max_epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X_norm[idx]
            y_batch = y[idx]
            h = x_batch @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            g = softmax_grad(logits, y_batch)
            grad_W2 = h_relu.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[h <= 0] = 0
            grad_W1 = x_batch.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x46454154
    out = struct.pack("<4i", magic, N_FEATS, N_HIDDEN, N_CLASSES)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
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

static void extract_features(const unsigned char *x_bytes, float *feats) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (float)x_bytes[i] - 127.5f;

    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0f;

    float std = 0.0f, xmin = x[0], xmax = x[0];
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        std += d * d;
        if (x[i] < xmin) xmin = x[i];
        if (x[i] > xmax) xmax = x[i];
    }
    std = sqrtf(std / 64.0f);

    float max_abs_diff1 = 0.0f, sum_abs_diff1 = 0.0f;
    for (int i = 1; i < 64; i++) {
        float d = fabsf(x[i] - x[i-1]);
        sum_abs_diff1 += d;
        if (d > max_abs_diff1) max_abs_diff1 = d;
    }
    float mean_abs_diff1 = sum_abs_diff1 / 63.0f;

    float max_abs_diff2 = 0.0f;
    for (int i = 2; i < 64; i++) {
        float d = fabsf(x[i] - 2.0f * x[i-1] + x[i-2]);
        if (d > max_abs_diff2) max_abs_diff2 = d;
    }

    float xc[64], denom = 0.0f;
    for (int i = 0; i < 64; i++) {
        xc[i] = x[i] - mean;
        denom += xc[i] * xc[i];
    }
    float autocorr_1 = 0.0f, autocorr_2 = 0.0f;
    if (denom > 0.0f) {
        float num1 = 0.0f, num2 = 0.0f;
        for (int i = 1; i < 64; i++) num1 += xc[i] * xc[i-1];
        for (int i = 2; i < 64; i++) num2 += xc[i] * xc[i-2];
        autocorr_1 = num1 / denom;
        autocorr_2 = num2 / denom;
    }

    int zc = 0;
    for (int i = 1; i < 64; i++) if (xc[i] * xc[i-1] < 0.0f) zc++;
    float zero_crossings = (float)zc / 63.0f;

    float thresh_high = mean + 3.0f * std;
    float thresh_low = mean - 3.0f * std;
    int spike_high_cnt = 0, spike_low_cnt = 0;
    for (int i = 0; i < 64; i++) {
        if (x[i] > thresh_high) spike_high_cnt++;
        if (x[i] < thresh_low) spike_low_cnt++;
    }
    float spike_high = (float)spike_high_cnt / 64.0f;
    float spike_low = (float)spike_low_cnt / 64.0f;

    float sum1 = 0.0f, sum2 = 0.0f;
    for (int i = 0; i < 32; i++) sum1 += x[i];
    for (int i = 32; i < 64; i++) sum2 += x[i];
    float level_shift = sum2 / 32.0f - sum1 / 32.0f;

    float e1 = 0.0f, e2 = 0.0f;
    for (int i = 0; i < 32; i++) e1 += x[i] * x[i];
    for (int i = 32; i < 64; i++) e2 += x[i] * x[i];
    e1 /= 32.0f; e2 /= 32.0f;
    float energy_ratio = e2 / (e1 + 1e-6f);

    float fft_real_1 = 0.0f, fft_imag_1 = 0.0f;
    for (int i = 0; i < 64; i++) {
        float angle = 2.0f * 3.14159265358979323846f * i / 64.0f;
        float cos1 = cosf(angle);
        float sin1 = sinf(angle);
        fft_real_1 += x[i] * cos1;
        fft_imag_1 -= x[i] * sin1;
    }
    fft_real_1 /= 32.0f;
    fft_imag_1 /= 32.0f;

    feats[0] = mean; feats[1] = std; feats[2] = xmin; feats[3] = xmax;
    feats[4] = max_abs_diff1; feats[5] = mean_abs_diff1; feats[6] = max_abs_diff2;
    feats[7] = autocorr_1; feats[8] = autocorr_2; feats[9] = zero_crossings;
    feats[10] = spike_high; feats[11] = spike_low; feats[12] = level_shift;
    feats[13] = energy_ratio; feats[14] = fft_real_1; feats[15] = fft_imag_1;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);

    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x46454154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feats = hdr[1], n_hidden = hdr[2], n_classes = hdr[3];
    if (n_feats != 16 || n_hidden != 16 || n_classes != 2) {
        fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (16*2 + 16*16 + 16 + 16*2 + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *ptr = (float *)(hdr + 4);
    float *feat_mean = ptr; ptr += 16;
    float *feat_std = ptr; ptr += 16;
    float *W1 = ptr; ptr += 16 * 16;
    float *b1 = ptr; ptr += 16;
    float *W2 = ptr; ptr += 16 * 2;
    float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[16], h[16], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        extract_features(xi, feats);
        for (int j = 0; j < 16; j++) feats[j] = (feats[j] - feat_mean[j]) / feat_std[j];
        for (int u = 0; u < 16; u++) {
            float sum = b1[u];
            for (int j = 0; j < 16; j++) sum += feats[j] * W1[j * 16 + u];
            h[u] = sum > 0.0f ? sum : 0.0f;
        }
        for (int c = 0; c < 2; c++) {
            float sum = b2[c];
            for (int u = 0; u < 16; u++) sum += h[u] * W2[u * 2 + c];
            logits[c] = sum;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```