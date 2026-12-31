```hypothesis
Family: label-statmlp. Handcrafted statistical features (moments, differences, spectral magnitudes) capture the three anomaly types (spike, level shift, frequency change) better than raw bytes. A small MLP (16→32→2) on these features should exceed linear accuracy with minimal compute. If dev accuracy ≤0.9695 (linear's best) or instructions/item >50k, the approach fails.
```

```python
"""label-statmlp: statistical features + small MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, struct, sys, math

import numpy as np

SEED = 1
HIDDEN = 32
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 200
NUM_FEATURES = 16
NUM_CLASSES = 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(bytes_arr):
    """bytes_arr: uint8[64] -> float32[16]"""
    x = (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0
    feat = np.zeros(NUM_FEATURES, dtype=np.float32)
    # 1 mean, 2 std
    feat[0] = x.mean()
    feat[1] = x.std()
    # 3 min, 4 max
    feat[2] = x.min()
    feat[3] = x.max()
    # first differences
    diff1 = x[1:] - x[:-1]
    # 5 mean abs diff1, 6 std diff1, 7 max abs diff1
    feat[4] = np.abs(diff1).mean()
    feat[5] = diff1.std()
    feat[6] = np.abs(diff1).max()
    # second differences
    diff2 = diff1[1:] - diff1[:-1]
    # 8 mean diff2, 9 std diff2
    feat[7] = diff2.mean()
    feat[8] = diff2.std()
    # 10 zero crossings
    zero_cross = np.sum((x[:-1] >= 0) & (x[1:] < 0)) + np.sum((x[:-1] < 0) & (x[1:] >= 0))
    feat[9] = float(zero_cross)
    # 11-14 FFT magnitudes at k=1,2,3,4
    n = np.arange(64)
    for k in range(1, 5):
        angle = 2 * np.pi * k * n / 64
        real = np.sum(x * np.cos(angle))
        imag = -np.sum(x * np.sin(angle))
        feat[9 + k] = np.sqrt(real * real + imag * imag)
    # 15 total power
    feat[14] = np.sum(x * x)
    # 16 high frequency power
    feat[15] = np.sum(diff1 * diff1)
    return feat


def softmax_cross_entropy_grad(logits, labels):
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(len(labels)), labels] -= 1.0
    return probs / len(labels)


def train_loop(X, y, feat_mean, feat_std, rng, epochs=EPOCHS):
    n, d = X.shape
    W1 = rng.normal(0, np.sqrt(2.0 / d), (HIDDEN, d)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = rng.normal(0, np.sqrt(2.0 / HIDDEN), (NUM_CLASSES, HIDDEN)).astype(np.float32)
    b2 = np.zeros(NUM_CLASSES, np.float32)
    mW1, vW1 = np.zeros_like(W1), np.zeros_like(W1)
    mb1, vb1 = np.zeros_like(b1), np.zeros_like(b1)
    mW2, vW2 = np.zeros_like(W2), np.zeros_like(W2)
    mb2, vb2 = np.zeros_like(b2), np.zeros_like(b2)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = (X[idx] - feat_mean) / feat_std
            yy = y[idx]
            h = x @ W1.T + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2.T + b2
            g = softmax_cross_entropy_grad(logits, yy)
            gh_relu = g @ W2
            gh = gh_relu * (h > 0)
            grad_W2 = g.T @ h_relu + L2 * W2
            grad_b2 = g.sum(axis=0)
            grad_W1 = gh.T @ x + L2 * W1
            grad_b1 = gh.sum(axis=0)
            t += 1
            for param, grad, m, v in [(W1, grad_W1, mW1, vW1), (b1, grad_b1, mb1, vb1),
                                       (W2, grad_W2, mW2, vW2), (b2, grad_b2, mb2, vb2)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W1, b1, W2, b2


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    val_split = int(0.8 * n)
    # compute features on all data
    feats = np.array([compute_features(x) for x in X_bytes], dtype=np.float32)
    # use tuning split (last 20%) only for hyperparameter selection? We fix hyperparams, so just retrain on all.
    # But we follow the rule: choose settings on tuning split, then train on all.
    # Here we hardcode settings, so we train on all directly.
    rng = np.random.default_rng(SEED)
    feat_mean = feats.mean(axis=0)
    feat_std = feats.std(axis=0) + 1e-8
    W1, b1, W2, b2 = train_loop(feats, y, feat_mean, feat_std, rng)
    # write weights.bin
    magic = 0x46454154  # 'FEAT'
    out = struct.pack("<IIII", magic, NUM_FEATURES, HIDDEN, NUM_CLASSES)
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
/* label-statmlp inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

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
    for (int i = 0; i < 64; i++) {
        x[i] = (bytes[i] / 255.0f) * 8.0f - 4.0f;
    }
    /* 1 mean */
    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += x[i];
    float mean = sum / 64.0f;
    feat[0] = mean;
    /* 2 std */
    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        var += d * d;
    }
    feat[1] = sqrtf(var / 64.0f);
    /* 3 min, 4 max */
    float min = x[0], max = x[0];
    for (int i = 1; i < 64; i++) {
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
    }
    feat[2] = min; feat[3] = max;
    /* first differences */
    float diff1[63];
    for (int i = 0; i < 63; i++) diff1[i] = x[i+1] - x[i];
    /* 5 mean abs diff1 */
    float sum_abs_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) sum_abs_diff1 += fabsf(diff1[i]);
    feat[4] = sum_abs_diff1 / 63.0f;
    /* 6 std diff1 */
    float mean_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) mean_diff1 += diff1[i];
    mean_diff1 /= 63.0f;
    float var_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = diff1[i] - mean_diff1;
        var_diff1 += d * d;
    }
    feat[5] = sqrtf(var_diff1 / 63.0f);
    /* 7 max abs diff1 */
    float max_abs_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float ad = fabsf(diff1[i]);
        if (ad > max_abs_diff1) max_abs_diff1 = ad;
    }
    feat[6] = max_abs_diff1;
    /* second differences */
    float diff2[62];
    for (int i = 0; i < 62; i++) diff2[i] = diff1[i+1] - diff1[i];
    /* 8 mean diff2 */
    float mean_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) mean_diff2 += diff2[i];
    mean_diff2 /= 62.0f;
    feat[7] = mean_diff2;
    /* 9 std diff2 */
    float var_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d = diff2[i] - mean_diff2;
        var_diff2 += d * d;
    }
    feat[8] = sqrtf(var_diff2 / 62.0f);
    /* 10 zero crossings */
    int zero_cross = 0;
    for (int i = 1; i < 64; i++) {
        if ((x[i-1] >= 0 && x[i] < 0) || (x[i-1] < 0 && x[i] >= 0)) zero_cross++;
    }
    feat[9] = (float)zero_cross;
    /* 11-14 FFT magnitudes k=1..4 */
    for (int k = 1; k <= 4; k++) {
        float real = 0.0f, imag = 0.0f;
        for (int n = 0; n < 64; n++) {
            float angle = 2.0f * M_PI * k * n / 64.0f;
            real += x[n] * cosf(angle);
            imag -= x[n] * sinf(angle);
        }
        feat[9 + k] = sqrtf(real*real + imag*imag);
    }
    /* 15 total power */
    float power = 0.0f;
    for (int i = 0; i < 64; i++) power += x[i] * x[i];
    feat[14] = power;
    /* 16 high frequency power */
    float hp = 0.0f;
    for (int i = 0; i < 63; i++) hp += diff1[i] * diff1[i];
    feat[15] = hp;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 16 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int num_features = hd[1], hidden = hd[2], classes = hd[3];
    if (num_features != 16 || hidden != 32 || classes != 2) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    const float *ptr = (const float *)(hd + 4);
    const float *feat_mean = ptr; ptr += num_features;
    const float *feat_std  = ptr; ptr += num_features;
    const float *W1 = ptr; ptr += (size_t)hidden * num_features;
    const float *b1 = ptr; ptr += hidden;
    const float *W2 = ptr; ptr += (size_t)classes * hidden;
    const float *b2 = ptr; ptr += classes;
    if ((unsigned char *)ptr != wb + nw) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], hidden_act[32], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < 16; j++) feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        /* hidden layer */
        for (int j = 0; j < hidden; j++) {
            float acc = b1[j];
            for (int k = 0; k < num_features; k++) acc += feat[k] * W1[(size_t)j * num_features + k];
            hidden_act[j] = acc > 0.0f ? acc : 0.0f;
        }
        /* output layer */
        for (int c = 0; c < classes; c++) {
            float acc = b2[c];
            for (int j = 0; j < hidden; j++) acc += hidden_act[j] * W2[(size_t)c * hidden + j];
            logits[c] = acc;
        }
        unsigned char best = 0;
        for (int c = 1; c < classes; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```