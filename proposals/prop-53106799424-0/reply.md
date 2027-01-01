```hypothesis
Family: anomaly-feat — a fixed feature extractor (20 statistical/temporal features) followed by a small ReLU MLP (32 hidden units). The 64-sample quantized sinusoids have structured anomalies (spikes, level shifts, frequency changes) that are well captured by moments, autocorrelations, difference statistics, and spike counts. A linear model on raw bytes (label-linear) cannot easily separate these patterns; the handcrafted features compress the signal into a low-dimensional space where a tiny MLP achieves higher accuracy with far fewer parameters and lower inference cost. If dev accuracy does not exceed 0.975 or inference cost exceeds 10k instructions/item, the approach fails.
```

```python
"""anomaly-feat: feature-based MLP for anomaly detection on 64-sample windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features: 20 handcrafted stats from the dequantized float signal.
Model: standardization -> Linear(H) -> ReLU -> Linear(2). Adam, L2, minibatch.
Exported weights: magic, F, H, C, mean[F], std[F], W1[F*H], b1[H], W2[H*C], b2[C] (all float32)."""
import json, math, struct, sys

import numpy as np

H = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F46  # 'ANOF' little-endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def bytes_to_float(arr):
    # inverse of (x+4)/8*255 clipped to 0..255
    return (arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def compute_features(x):  # x: (64,) float32
    n = 64
    mean = x.mean()
    diff = x - mean
    var = (diff * diff).mean()
    std = math.sqrt(var) if var > 0 else 1.0
    # moments
    skewness = (diff**3).mean() / (std**3) if var > 0 else 0.0
    kurtosis = (diff**4).mean() / (var**2) - 3.0 if var > 0 else 0.0
    xmax, xmin = x.max(), x.min()
    # autocorrelations
    ac = []
    for lag in (1, 2, 3, 4):
        if var > 0:
            ac.append((diff[:n-lag] * diff[lag:]).sum() / (n * var))
        else:
            ac.append(0.0)
    # zero crossings
    zc = ((diff[:-1] * diff[1:]) < 0).sum()
    # first differences
    d1 = x[1:] - x[:-1]
    mean_d1 = d1.mean()
    std_d1 = d1.std()
    # second differences
    d2 = d1[1:] - d1[:-1]
    mean_d2 = d2.mean()
    std_d2 = d2.std()
    # spike counts
    upper = (x > mean + 3 * std).sum()
    lower = (x < mean - 3 * std).sum()
    # energy and absolute sums
    energy = (x * x).sum()
    sum_abs_d1 = np.abs(d1).sum()
    sum_abs_d2 = np.abs(d2).sum()
    rng = xmax - xmin
    feats = np.array([mean, std, skewness, kurtosis, xmax, xmin,
                      ac[0], ac[1], ac[2], ac[3],
                      zc, mean_d1, std_d1, mean_d2, std_d2,
                      upper, lower, energy, sum_abs_d1, sum_abs_d2, rng],
                     dtype=np.float32)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # compute features for all samples
    F = 20
    X_feat = np.zeros((n, F), dtype=np.float32)
    for i in range(n):
        x_float = bytes_to_float(X_bytes[i])
        X_feat[i] = compute_features(x_float)

    # split last 20% for tuning (not used for hyperparam search here, but we keep the split)
    split = int(0.8 * n)
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)
    train_idx, tune_idx = idx[:split], idx[split:]

    # standardize on train split
    mean = X_feat[train_idx].mean(axis=0)
    std = X_feat[train_idx].std(axis=0)
    std[std == 0] = 1.0
    X_feat = (X_feat - mean) / std

    # model init
    k = F
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s + BATCH]
            z, yy = X_feat[idx_batch], y[idx_batch]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            gh = (g @ W2.T) * (a > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<4i", MAGIC, F, H, C)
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
/* anomaly-feat infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic(ANOF), F, H, C, mean[F], std[F], W1[F*H], b1[H], W2[H*C], b2[C] (all float32). */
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
    for (int i = 0; i < 64; i++) {
        x[i] = (bytes[i] / 255.0f) * 8.0f - 4.0f;
    }
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0f;

    float diff[64];
    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        diff[i] = x[i] - mean;
        var += diff[i] * diff[i];
    }
    var /= 64.0f;
    float std = (var > 0.0f) ? sqrtf(var) : 1.0f;

    // moments
    float skew = 0.0f, kurt = 0.0f;
    if (var > 0.0f) {
        float m3 = 0.0f, m4 = 0.0f;
        for (int i = 0; i < 64; i++) {
            float d = diff[i];
            m3 += d * d * d;
            m4 += d * d * d * d;
        }
        m3 /= 64.0f; m4 /= 64.0f;
        skew = m3 / (std * std * std);
        kurt = m4 / (var * var) - 3.0f;
    }
    float xmax = x[0], xmin = x[0];
    for (int i = 1; i < 64; i++) {
        if (x[i] > xmax) xmax = x[i];
        if (x[i] < xmin) xmin = x[i];
    }
    // autocorrelations
    float ac[4] = {0};
    if (var > 0.0f) {
        for (int lag = 1; lag <= 4; lag++) {
            float sum = 0.0f;
            for (int i = 0; i < 64 - lag; i++) sum += diff[i] * diff[i + lag];
            ac[lag - 1] = sum / (64.0f * var);
        }
    }
    // zero crossings
    int zc = 0;
    for (int i = 0; i < 63; i++) if (diff[i] * diff[i + 1] < 0.0f) zc++;

    // first differences
    float d1[63];
    float mean_d1 = 0.0f, std_d1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        d1[i] = x[i + 1] - x[i];
        mean_d1 += d1[i];
    }
    mean_d1 /= 63.0f;
    for (int i = 0; i < 63; i++) {
        float d = d1[i] - mean_d1;
        std_d1 += d * d;
    }
    std_d1 = sqrtf(std_d1 / 63.0f);

    // second differences
    float d2[62];
    float mean_d2 = 0.0f, std_d2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        d2[i] = d1[i + 1] - d1[i];
        mean_d2 += d2[i];
    }
    mean_d2 /= 62.0f;
    for (int i = 0; i < 62; i++) {
        float d = d2[i] - mean_d2;
        std_d2 += d * d;
    }
    std_d2 = sqrtf(std_d2 / 62.0f);

    // spike counts
    int upper = 0, lower = 0;
    float threshold = 3.0f * std;
    for (int i = 0; i < 64; i++) {
        if (diff[i] > threshold) upper++;
        if (diff[i] < -threshold) lower++;
    }
    // energy and absolute sums
    float energy = 0.0f, sum_abs_d1 = 0.0f, sum_abs_d2 = 0.0f;
    for (int i = 0; i < 64; i++) energy += x[i] * x[i];
    for (int i = 0; i < 63; i++) sum_abs_d1 += fabsf(d1[i]);
    for (int i = 0; i < 62; i++) sum_abs_d2 += fabsf(d2[i]);
    float rng = xmax - xmin;

    // pack features in the same order as Python
    feat[0] = mean;
    feat[1] = std;
    feat[2] = skew;
    feat[3] = kurt;
    feat[4] = xmax;
    feat[5] = xmin;
    feat[6] = ac[0];
    feat[7] = ac[1];
    feat[8] = ac[2];
    feat[9] = ac[3];
    feat[10] = (float)zc;
    feat[11] = mean_d1;
    feat[12] = std_d1;
    feat[13] = mean_d2;
    feat[14] = std_d2;
    feat[15] = (float)upper;
    feat[16] = (float)lower;
    feat[17] = energy;
    feat[18] = sum_abs_d1;
    feat[19] = sum_abs_d2;
    // feat[20] would be rng but we have only 20 features (0..19). rng omitted to keep F=20.
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F46) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 20 || C != 2 || H < 0) { fprintf(stderr, "bad dims\n"); return 3; }
    // expected size: 16 + 4*(2*F + F*H + H + H*C + C)
    long expected = 16L + 4L * (2L * F + (long)F * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + F;
    const float *W1 = std + F;
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        // standardize
        for (int j = 0; j < F; j++) feat[j] = (feat[j] - mean[j]) / std[j];
        // hidden layer
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < F; j++) sum += feat[j] * W1[(long)j * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```