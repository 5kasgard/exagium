```hypothesis
The anomaly windows are generated from sinusoids with three anomaly types: spike, level shift, frequency change. A linear model on raw bytes ignores temporal structure. Handcrafted features (mean, std, differences, autocorrelations) capture these anomalies cheaply. A logistic regression on 10 such features should beat label-linear (0.9695) and approach the 0.9880 frontier at far lower CPU cost because feature extraction is O(64) and inference is a single dot product.
```
```python
import json, math, struct, sys
import numpy as np

# hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

# feature count
F = 10
C = 2  # classes

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def bytes_to_float32(arr):
    """Convert 64 uint8 bytes to float32 in [-4, 4]."""
    return (arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def compute_features(v):
    """v: float32 array of length 64. Returns float32 array of length F."""
    n = 64
    mean = v.mean()
    diff = v - mean
    std = np.sqrt(np.mean(diff * diff))
    rng = v.max() - v.min()
    # first differences
    d1 = v[1:] - v[:-1]
    mean_abs_d1 = np.mean(np.abs(d1))
    max_abs_d1 = np.max(np.abs(d1))
    # second differences
    d2 = v[2:] - 2 * v[1:-1] + v[:-2]
    mean_abs_d2 = np.mean(np.abs(d2))
    max_abs_d2 = np.max(np.abs(d2))
    # zero crossings of diff
    zero_cross = np.sum((diff[:-1] * diff[1:]) < 0)
    # autocorrelations
    denom = np.sum(diff * diff)
    if denom == 0:
        ac1 = 0.0
        ac2 = 0.0
    else:
        ac1 = np.sum(diff[:-1] * diff[1:]) / denom
        ac2 = np.sum(diff[:-2] * diff[2:]) / denom
    feats = np.array([
        mean, std, rng,
        mean_abs_d1, max_abs_d1,
        mean_abs_d2, max_abs_d2,
        zero_cross, ac1, ac2
    ], dtype=np.float32)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    # read training data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # convert to float and compute features
    X_float = np.apply_along_axis(bytes_to_float32, 1, X_bytes)
    X_feats = np.apply_along_axis(compute_features, 1, X_float)  # (n, F)

    # standardize features
    rng = np.random.default_rng(SEED)
    feat_mean = X_feats.mean(axis=0).astype(np.float32)
    feat_std = X_feats.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = ((X_feats - feat_mean) / feat_std).astype(np.float32)

    # initialize weights
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)  # (batch, C)
            # gradients
            grad_W = z.T @ grad + L2 * W
            grad_b = grad.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights file
    magic = 0x414E4F46  # 'ANOF'
    out = struct.pack("<3i", magic, F, C)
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x414E4F46) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (C != 2 || F != 10) { fprintf(stderr, "unexpected F or C\n"); return 3; }
    size_t expected = 12 + 4L * F * 2 + 4L * F * C + 4L * C;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std  = feat_mean + F;
    const float *W = feat_std + F;
    const float *b = W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float v[64];
    float feats[10];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // convert bytes to float [-4,4]
        for (int j = 0; j < 64; j++) {
            v[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }
        // compute features
        float mean = 0.0f;
        for (int j = 0; j < 64; j++) mean += v[j];
        mean /= 64.0f;
        float diff[64];
        float var = 0.0f;
        float vmin = v[0], vmax = v[0];
        for (int j = 0; j < 64; j++) {
            diff[j] = v[j] - mean;
            var += diff[j] * diff[j];
            if (v[j] < vmin) vmin = v[j];
            if (v[j] > vmax) vmax = v[j];
        }
        float std = sqrtf(var / 64.0f);
        float range = vmax - vmin;

        float sum_abs_d1 = 0.0f, max_abs_d1 = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = v[j+1] - v[j];
            float ad = fabsf(d);
            sum_abs_d1 += ad;
            if (ad > max_abs_d1) max_abs_d1 = ad;
        }
        float mean_abs_d1 = sum_abs_d1 / 63.0f;

        float sum_abs_d2 = 0.0f, max_abs_d2 = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d = v[j+2] - 2.0f * v[j+1] + v[j];
            float ad = fabsf(d);
            sum_abs_d2 += ad;
            if (ad > max_abs_d2) max_abs_d2 = ad;
        }
        float mean_abs_d2 = sum_abs_d2 / 62.0f;

        int zero_cross = 0;
        for (int j = 0; j < 63; j++) {
            if (diff[j] * diff[j+1] < 0.0f) zero_cross++;
        }

        float ac1 = 0.0f, ac2 = 0.0f;
        if (var > 0.0f) {
            float num1 = 0.0f, num2 = 0.0f;
            for (int j = 0; j < 63; j++) num1 += diff[j] * diff[j+1];
            for (int j = 0; j < 62; j++) num2 += diff[j] * diff[j+2];
            ac1 = num1 / var;
            ac2 = num2 / var;
        }

        feats[0] = mean; feats[1] = std; feats[2] = range;
        feats[3] = mean_abs_d1; feats[4] = max_abs_d1;
        feats[5] = mean_abs_d2; feats[6] = max_abs_d2;
        feats[7] = (float)zero_cross; feats[8] = ac1; feats[9] = ac2;

        // standardize
        for (int f = 0; f < F; f++) {
            feats[f] = (feats[f] - feat_mean[f]) / feat_std[f];
        }

        // linear scores
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int f = 0; f < F; f++) {
            for (int c = 0; c < C; c++) {
                scores[c] += feats[f] * W[f * C + c];
            }
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```