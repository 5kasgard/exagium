```hypothesis
Family: label-statlog (statistical features + small MLP). The 64-byte windows are quantized noisy sinusoids; anomalies are spikes, level shifts, or frequency changes. Handcrafted statistical features (mean, variance, differences, autocorrelation, zero-crossings) capture these distortions better than raw bytes. A 1-hidden-layer MLP (16 ReLU units) on 17 standardized features adds nonlinearity while staying extremely fast at inference (no per-byte tables). If dev accuracy does not exceed label-linear's ~0.97, the feature set is insufficient.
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


def extract_features(bytes64):
    x = np.frombuffer(bytes64, dtype=np.uint8).astype(np.float32)
    feats = []
    feats.append(x.mean())
    feats.append(x.std())
    feats.append(x.max())
    feats.append(x.min())
    feats.append(x.max() - x.min())
    diff = x[1:] - x[:-1]
    feats.append(diff.mean())
    feats.append(diff.std())
    feats.append(diff.max())
    feats.append(diff.min())
    feats.append(np.abs(diff).mean())
    diff2 = x[2:] - 2 * x[1:-1] + x[:-2]
    feats.append(diff2.mean())
    feats.append(diff2.std())
    for lag in (1, 2, 3):
        if len(x) > lag:
            corr = np.corrcoef(x[:-lag], x[lag:])[0, 1]
            feats.append(corr if not np.isnan(corr) else 0.0)
        else:
            feats.append(0.0)
    feats.append((x ** 2).sum())
    signs = np.sign(diff)
    zero_cross = ((signs[:-1] * signs[1:]) < 0).sum()
    feats.append(float(zero_cross))
    return np.array(feats, dtype=np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(X_bytes)
    feat_list = [extract_features(b) for b in X_bytes]
    X = np.stack(feat_list)
    F = X.shape[1]
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std
    rng = np.random.default_rng(SEED)
    if H:
        W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((F, C), np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X[idx], y[idx]
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                logits = h @ W2 + b2
            else:
                logits = z @ W1 + b1
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)
            if H:
                grad_W2 = h.T @ grad_logits + L2 * W2
                grad_b2 = grad_logits.sum(axis=0)
                grad_h = grad_logits @ W2.T
                grad_a = grad_h * (a > 0)
                grad_W1 = z.T @ grad_a + L2 * W1
                grad_b1 = grad_a.sum(axis=0)
                grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            else:
                grad_W1 = z.T @ grad_logits + L2 * W1
                grad_b1 = grad_logits.sum(axis=0)
                grads = [grad_W1, grad_b1]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    magic = 0x5354414C  # "STAT"
    out = struct.pack("<4i", magic, F, H, C)
    out += mean.astype(np.float32).tobytes()
    out += std.astype(np.float32).tobytes()
    for p in params:
        out += p.astype(np.float32).tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Statistical features + small MLP for anomaly detection. */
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
    float f[64];
    for (int i = 0; i < 64; i++) f[i] = (float)x[i];

    // mean, std, max, min
    float sum = 0.0f, sum2 = 0.0f;
    float maxv = f[0], minv = f[0];
    for (int i = 0; i < 64; i++) {
        sum += f[i];
        sum2 += f[i] * f[i];
        if (f[i] > maxv) maxv = f[i];
        if (f[i] < minv) minv = f[i];
    }
    float mean = sum / 64.0f;
    float variance = sum2 / 64.0f - mean * mean;
    float std = variance > 0.0f ? sqrtf(variance) : 1.0f;

    feat[0] = mean;
    feat[1] = std;
    feat[2] = maxv;
    feat[3] = minv;
    feat[4] = maxv - minv;

    // first differences
    float diff[63];
    for (int i = 0; i < 63; i++) diff[i] = f[i+1] - f[i];
    float sum_diff = 0.0f, sum2_diff = 0.0f;
    float max_diff = diff[0], min_diff = diff[0];
    for (int i = 0; i < 63; i++) {
        sum_diff += diff[i];
        sum2_diff += diff[i] * diff[i];
        if (diff[i] > max_diff) max_diff = diff[i];
        if (diff[i] < min_diff) min_diff = diff[i];
    }
    float mean_diff = sum_diff / 63.0f;
    float var_diff = sum2_diff / 63.0f - mean_diff * mean_diff;
    float std_diff = var_diff > 0.0f ? sqrtf(var_diff) : 1.0f;
    float abs_mean_diff = 0.0f;
    for (int i = 0; i < 63; i++) abs_mean_diff += fabsf(diff[i]);
    abs_mean_diff /= 63.0f;

    feat[5] = mean_diff;
    feat[6] = std_diff;
    feat[7] = max_diff;
    feat[8] = min_diff;
    feat[9] = abs_mean_diff;

    // second differences
    float diff2[62];
    for (int i = 0; i < 62; i++) diff2[i] = f[i+2] - 2.0f * f[i+1] + f[i];
    float sum_diff2 = 0.0f, sum2_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        sum_diff2 += diff2[i];
        sum2_diff2 += diff2[i] * diff2[i];
    }
    float mean_diff2 = sum_diff2 / 62.0f;
    float var_diff2 = sum2_diff2 / 62.0f - mean_diff2 * mean_diff2;
    float std_diff2 = var_diff2 > 0.0f ? sqrtf(var_diff2) : 1.0f;

    feat[10] = mean_diff2;
    feat[11] = std_diff2;

    // autocorrelation at lag 1,2,3 (sample correlation, matching numpy.corrcoef)
    for (int lag = 1; lag <= 3; lag++) {
        int m = 64 - lag;
        float mean_a = 0.0f, mean_b = 0.0f;
        for (int i = 0; i < m; i++) {
            mean_a += f[i];
            mean_b += f[i+lag];
        }
        mean_a /= m;
        mean_b /= m;
        float cov = 0.0f, var_a = 0.0f, var_b = 0.0f;
        for (int i = 0; i < m; i++) {
            float da = f[i] - mean_a;
            float db = f[i+lag] - mean_b;
            cov += da * db;
            var_a += da * da;
            var_b += db * db;
        }
        if (m > 1) {
            cov /= (m - 1);
            var_a /= (m - 1);
            var_b /= (m - 1);
        } else {
            cov = 0.0f; var_a = 1.0f; var_b = 1.0f;
        }
        float corr = (var_a > 0.0f && var_b > 0.0f) ? cov / sqrtf(var_a * var_b) : 0.0f;
        feat[11 + lag] = corr; // indices 12,13,14
    }

    // energy (sum of squares)
    feat[15] = sum2;

    // zero-crossing rate of diff
    int zero_cross = 0;
    for (int i = 0; i < 62; i++) {
        if (diff[i] == 0.0f) continue;
        if (diff[i] * diff[i+1] < 0.0f) zero_cross++;
    }
    feat[16] = (float)zero_cross;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | (uint32_t)wb[3]<<24;
    if (magic != 0x5354414C) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t *hd = (int32_t *)(wb + 4);
    int F = hd[0], H = hd[1], C = hd[2];
    if (C != 2 || F != 17) { fprintf(stderr, "unexpected F or C\n"); return 3; }
    float *mean = (float *)(hd + 3);
    float *std = mean + F;
    float *W1 = std + F;
    float *b1 = W1 + (long)F * (H ? H : C);
    float *W2 = NULL, *b2 = NULL;
    if (H) {
        W2 = b1 + H;
        b2 = W2 + (long)H * C;
    }
    // validate size
    long expected = 16 + 4L * (2L * F + (H ? (long)F * H + H + (long)H * C + C : (long)F * C + C));
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F);
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        // standardize
        for (int j = 0; j < F; j++) feat[j] = (feat[j] - mean[j]) / std[j];
        // forward
        if (H) {
            for (int h = 0; h < H; h++) {
                float sum = b1[h];
                for (int j = 0; j < F; j++) sum += feat[j] * W1[(long)j * H + h];
                hidden[h] = sum > 0.0f ? sum : 0.0f;
            }
            for (int c = 0; c < C; c++) {
                float sum = b2[c];
                for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
                logits[c] = sum;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float sum = b1[c];
                for (int j = 0; j < F; j++) sum += feat[j] * W1[(long)j * C + c];
                logits[c] = sum;
            }
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```