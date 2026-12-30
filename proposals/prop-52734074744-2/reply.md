```hypothesis
Family: label-spectral. Computes 12 temporal/spectral features (max differences, half-window stats, autocorrelations, DFT bins 1/2/4, total power) then logistic regression. Anomalies (spikes, level shifts, frequency changes) manifest strongly in these features; raw bytes dilute signal. Expect >95% dev accuracy vs ~90% for label-linear at similar CPU cost. Fails if anomalies don't affect chosen features or if feature noise overwhelms signal.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(bytes_arr):
    return (bytes_arr.astype(np.float32) * (8.0 / 255.0)) - 4.0


def compute_features(X_bytes):
    n = X_bytes.shape[0]
    X = dequantize(X_bytes)

    diff1 = X[:, 1:] - X[:, :-1]
    diff2 = diff1[:, 1:] - diff1[:, :-1]

    feats = np.zeros((n, 12), dtype=np.float32)
    feats[:, 0] = np.max(np.abs(diff1), axis=1)
    feats[:, 1] = np.max(np.abs(diff2), axis=1)
    feats[:, 2] = np.mean(X[:, :32], axis=1) - np.mean(X[:, 32:], axis=1)
    std1 = np.std(X[:, :32], axis=1)
    std2 = np.std(X[:, 32:], axis=1)
    feats[:, 3] = std1 / (std2 + 1e-6)
    feats[:, 4] = np.mean(np.abs(diff1), axis=1)
    feats[:, 5] = np.std(diff1, axis=1)

    d1_mean = np.mean(diff1, axis=1, keepdims=True)
    d1c = diff1 - d1_mean
    num1 = np.sum(d1c[:, :-1] * d1c[:, 1:], axis=1)
    num2 = np.sum(d1c[:, :-2] * d1c[:, 2:], axis=1)
    den = np.sum(d1c * d1c, axis=1) + 1e-8
    feats[:, 6] = num1 / den
    feats[:, 7] = num2 / den

    N = 64
    for k_idx, k in enumerate([1, 2, 4]):
        angles = 2 * np.pi * k * np.arange(N) / N
        cos_vals = np.cos(angles).astype(np.float32)
        sin_vals = np.sin(angles).astype(np.float32)
        real_part = np.dot(X, cos_vals)
        imag_part = np.dot(X, sin_vals)
        feats[:, 8 + k_idx] = np.sqrt(real_part**2 + imag_part**2)

    feats[:, 11] = np.mean(X**2, axis=1)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    Z = compute_features(X_bytes)
    n, k = Z.shape
    assert k == 12

    rng = np.random.default_rng(SEED)
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z_norm = (Z - feat_mean) / feat_std

    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_norm[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<3i", 0x53504543, k, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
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

static inline float dequant(unsigned char b) {
    return b * (8.0f / 255.0f) - 4.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 12 || hd[0] != 0x53504543) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_feat = hd[1], C = hd[2];
    if (C != 2 || n_feat != 12) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12L + (long)n_feat * 4 * 2 + (long)n_feat * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std = feat_mean + n_feat;
    const float *W = feat_std + n_feat;
    const float *b = W + (long)n_feat * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float features[12];
    float logits[2];

    const float PI = 3.14159265358979323846f;
    float cos1[64], sin1[64], cos2[64], sin2[64], cos4[64], sin4[64];
    for (int n = 0; n < 64; n++) {
        float a1 = 2 * PI * 1 * n / 64;
        float a2 = 2 * PI * 2 * n / 64;
        float a4 = 2 * PI * 4 * n / 64;
        cos1[n] = cosf(a1); sin1[n] = sinf(a1);
        cos2[n] = cosf(a2); sin2[n] = sinf(a2);
        cos4[n] = cosf(a4); sin4[n] = sinf(a4);
    }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        float X[64];
        for (int j = 0; j < 64; j++) X[j] = dequant(xi[j]);

        float max_diff1 = 0;
        float diff1[63];
        for (int j = 0; j < 63; j++) {
            diff1[j] = X[j+1] - X[j];
            float ad = fabsf(diff1[j]);
            if (ad > max_diff1) max_diff1 = ad;
        }
        features[0] = max_diff1;

        float max_diff2 = 0;
        for (int j = 0; j < 62; j++) {
            float d2 = diff1[j+1] - diff1[j];
            float ad = fabsf(d2);
            if (ad > max_diff2) max_diff2 = ad;
        }
        features[1] = max_diff2;

        float sum1 = 0, sum2 = 0;
        for (int j = 0; j < 32; j++) sum1 += X[j];
        for (int j = 32; j < 64; j++) sum2 += X[j];
        features[2] = sum1/32.0f - sum2/32.0f;

        float mean1 = sum1/32.0f, mean2 = sum2/32.0f;
        float var1 = 0, var2 = 0;
        for (int j = 0; j < 32; j++) { float d = X[j] - mean1; var1 += d*d; }
        for (int j = 32; j < 64; j++) { float d = X[j] - mean2; var2 += d*d; }
        var1 /= 32.0f; var2 /= 32.0f;
        features[3] = sqrtf(var1) / (sqrtf(var2) + 1e-6f);

        float sum_abs_diff1 = 0;
        for (int j = 0; j < 63; j++) sum_abs_diff1 += fabsf(diff1[j]);
        features[4] = sum_abs_diff1 / 63.0f;

        float mean_diff1 = 0;
        for (int j = 0; j < 63; j++) mean_diff1 += diff1[j];
        mean_diff1 /= 63.0f;
        float var_diff1 = 0;
        for (int j = 0; j < 63; j++) { float d = diff1[j] - mean_diff1; var_diff1 += d*d; }
        var_diff1 /= 63.0f;
        features[5] = sqrtf(var_diff1);

        float num1 = 0, den1 = 0;
        for (int j = 0; j < 62; j++) {
            float d1 = diff1[j] - mean_diff1;
            float d2 = diff1[j+1] - mean_diff1;
            num1 += d1 * d2;
            den1 += d1 * d1;
        }
        float d_last = diff1[62] - mean_diff1;
        den1 += d_last * d_last;
        features[6] = (den1 > 1e-8f) ? num1 / den1 : 0.0f;

        float num2 = 0;
        for (int j = 0; j < 61; j++) {
            float d1 = diff1[j] - mean_diff1;
            float d2 = diff1[j+2] - mean_diff1;
            num2 += d1 * d2;
        }
        features[7] = (den1 > 1e-8f) ? num2 / den1 : 0.0f;

        float real1 = 0, imag1 = 0, real2 = 0, imag2 = 0, real4 = 0, imag4 = 0;
        for (int j = 0; j < 64; j++) {
            real1 += X[j] * cos1[j]; imag1 += X[j] * sin1[j];
            real2 += X[j] * cos2[j]; imag2 += X[j] * sin2[j];
            real4 += X[j] * cos4[j]; imag4 += X[j] * sin4[j];
        }
        features[8] = sqrtf(real1*real1 + imag1*imag1);
        features[9] = sqrtf(real2*real2 + imag2*imag2);
        features[10] = sqrtf(real4*real4 + imag4*imag4);

        float total_power = 0;
        for (int j = 0; j < 64; j++) total_power += X[j] * X[j];
        features[11] = total_power / 64.0f;

        for (int f = 0; f < 12; f++) {
            features[f] = (features[f] - feat_mean[f]) / feat_std[f];
        }

        logits[0] = b[0];
        logits[1] = b[1];
        for (int f = 0; f < 12; f++) {
            logits[0] += features[f] * W[f * 2 + 0];
            logits[1] += features[f] * W[f * 2 + 1];
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```