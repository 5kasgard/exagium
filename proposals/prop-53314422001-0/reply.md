```hypothesis
Family "anomfeat-mlp": extract 16 hand-crafted features (mean, std, range, max deviation, 1st-diff stats, autocorrelations at lags 1-3, FFT magnitudes at 4 frequencies, skewness, kurtosis, median) from each 64-sample window, normalize per feature, then classify with a 16-hidden-unit ReLU MLP. The features directly target the three anomaly types (spike, level shift, frequency change) and are cheap to compute. Expect >0.97 dev accuracy at <10k instructions/item. Failure if accuracy ≤ label-linear (0.9695) or cost >10k.
```
```python
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X_bytes):
    # X_bytes: (n, 64) uint8
    n = X_bytes.shape[0]
    x = (X_bytes.astype(np.float64) / 255.0) * 8.0 - 4.0
    feats = np.zeros((n, 16), dtype=np.float64)
    for i in range(n):
        xi = x[i]
        mu = xi.mean()
        sigma = xi.std()
        r = xi.max() - xi.min()
        max_dev = np.abs(xi - mu).max()
        diff = np.diff(xi)
        max_abs_diff = np.abs(diff).max()
        mean_abs_diff = np.abs(diff).mean()
        if sigma > 0:
            ac1 = np.corrcoef(xi[:-1], xi[1:])[0, 1]
            ac2 = np.corrcoef(xi[:-2], xi[2:])[0, 1]
            ac3 = np.corrcoef(xi[:-3], xi[3:])[0, 1]
        else:
            ac1 = ac2 = ac3 = 0.0
        fft_mags = []
        for k_freq in [1, 2, 3, 4]:
            angle = -2.0 * np.pi * k_freq * np.arange(64) / 64.0
            real = np.sum(xi * np.cos(angle))
            imag = np.sum(xi * np.sin(angle))
            fft_mags.append(np.sqrt(real * real + imag * imag))
        if sigma > 0:
            z = (xi - mu) / sigma
            skew = np.mean(z ** 3)
            kurt = np.mean(z ** 4) - 3.0
        else:
            skew = kurt = 0.0
        sorted_xi = np.sort(xi)
        median = (sorted_xi[31] + sorted_xi[32]) / 2.0
        feats[i] = [mu, sigma, r, max_dev, max_abs_diff, mean_abs_diff,
                    ac1, ac2, ac3,
                    fft_mags[0], fft_mags[1], fft_mags[2], fft_mags[3],
                    skew, kurt, median]
    return feats.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 64 and C == 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    F = extract_features(X_bytes)
    mean = F.mean(axis=0)
    std = F.std(axis=0)
    std[std == 0] = 1.0
    Z = (F - mean) / std

    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = g @ W2.T
            gh[a <= 0] = 0
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    magic = 0x414E4F4D  # 'ANOM'
    out = struct.pack("<4i", magic, k, H, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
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

static void compute_features(const unsigned char *bytes, float *feat) {
    float x[64];
    float sum = 0.0f;
    for (int i = 0; i < 64; i++) {
        x[i] = (bytes[i] / 255.0f) * 8.0f - 4.0f;
        sum += x[i];
    }
    float mean = sum / 64.0f;
    float var = 0.0f;
    float min = x[0], max = x[0];
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        var += d * d;
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
    }
    var /= 64.0f;
    float std = sqrtf(var);
    float range = max - min;
    float max_dev = 0.0f;
    for (int i = 0; i < 64; i++) {
        float ad = fabsf(x[i] - mean);
        if (ad > max_dev) max_dev = ad;
    }
    float max_abs_diff = 0.0f, sum_abs_diff = 0.0f;
    for (int i = 0; i < 63; i++) {
        float diff = x[i + 1] - x[i];
        float ad = fabsf(diff);
        if (ad > max_abs_diff) max_abs_diff = ad;
        sum_abs_diff += ad;
    }
    float mean_abs_diff = sum_abs_diff / 63.0f;
    float ac1 = 0.0f, ac2 = 0.0f, ac3 = 0.0f;
    if (var > 0.0f) {
        float cov1 = 0.0f, cov2 = 0.0f, cov3 = 0.0f;
        for (int i = 0; i < 63; i++) cov1 += (x[i] - mean) * (x[i + 1] - mean);
        for (int i = 0; i < 62; i++) cov2 += (x[i] - mean) * (x[i + 2] - mean);
        for (int i = 0; i < 61; i++) cov3 += (x[i] - mean) * (x[i + 3] - mean);
        ac1 = cov1 / (63.0f * var);
        ac2 = cov2 / (62.0f * var);
        ac3 = cov3 / (61.0f * var);
    }
    float fft_mags[4];
    for (int k = 0; k < 4; k++) {
        float freq = k + 1;
        float real = 0.0f, imag = 0.0f;
        for (int i = 0; i < 64; i++) {
            float angle = -2.0f * M_PI * freq * i / 64.0f;
            real += x[i] * cosf(angle);
            imag += x[i] * sinf(angle);
        }
        fft_mags[k] = sqrtf(real * real + imag * imag);
    }
    float skew = 0.0f, kurt = 0.0f;
    if (std > 0.0f) {
        float sum3 = 0.0f, sum4 = 0.0f;
        for (int i = 0; i < 64; i++) {
            float z = (x[i] - mean) / std;
            float z3 = z * z * z;
            sum3 += z3;
            sum4 += z3 * z;
        }
        skew = sum3 / 64.0f;
        kurt = sum4 / 64.0f - 3.0f;
    }
    float sorted[64];
    memcpy(sorted, x, 64 * sizeof(float));
    for (int i = 1; i < 64; i++) {
        float key = sorted[i];
        int j = i - 1;
        while (j >= 0 && sorted[j] > key) {
            sorted[j + 1] = sorted[j];
            j--;
        }
        sorted[j + 1] = key;
    }
    float median = (sorted[31] + sorted[32]) / 2.0f;

    feat[0] = mean;
    feat[1] = std;
    feat[2] = range;
    feat[3] = max_dev;
    feat[4] = max_abs_diff;
    feat[5] = mean_abs_diff;
    feat[6] = ac1;
    feat[7] = ac2;
    feat[8] = ac3;
    feat[9] = fft_mags[0];
    feat[10] = fft_mags[1];
    feat[11] = fft_mags[2];
    feat[12] = fft_mags[3];
    feat[13] = skew;
    feat[14] = kurt;
    feat[15] = median;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int k = hd[1], H = hd[2], C = hd[3];
    long expected = 16 + 4L * k * 2 + 4L * k * H + 4L * H + 4L * H * C + 4L * C;
    if (nw != expected || k != 16 || C != 2) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mean = (const float *)(hd + 4);
    const float *std = mean + k;
    const float *W1 = std + k;
    const float *b1 = W1 + (long)k * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16];
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if (len != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, len); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < 16; j++) feat[j] = (feat[j] - mean[j]) / std[j];
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < 16; j++) sum += feat[j] * W1[(long)j * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    free(hidden);
    free(logits);
    return 0;
}
```