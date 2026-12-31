```hypothesis
The anommlp family computes 10 handcrafted time-series features (mean, std, range, half-window mean diff, max absolute difference, zero-crossing rates for full/first/second halves, energy difference, lag-1 autocorrelation) that directly target the three anomaly types (spike, level shift, frequency change). A small MLP (10-16-2) with ReLU hidden layer is trained on these features. This should exceed label-linear accuracy (0.9695) and approach the 0.9880 frontier at lower cost because the feature extractor is fixed and tiny, and the MLP has only ~300 parameters. If dev accuracy stays below 0.988, the feature set lacks discriminative power for the hardest anomalies.
```

```python
import json, math, struct, sys

import numpy as np

# MLP architecture
F = 10          # number of handcrafted features
H = 16          # hidden units
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

MAGIC = 0x414E4F4D  # 'ANOM' in little-endian bytes: 4D 4F 4E 41


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(x):
    """x: float32 array of length 64"""
    f = np.empty(F, dtype=np.float32)
    # 0: mean
    f[0] = x.mean()
    # 1: std
    f[1] = x.std()
    # 2: max - min
    f[2] = x.max() - x.min()
    # 3: mean first half - mean second half
    f[3] = x[:32].mean() - x[32:].mean()
    # 4: max absolute difference between consecutive samples
    diff = np.abs(np.diff(x))
    f[4] = diff.max()
    # 5: zero crossing rate full (63 intervals)
    signs = np.sign(x)
    zc_full = np.sum(signs[:-1] * signs[1:] < 0)
    f[5] = zc_full / 63.0
    # 6: zero crossing rate first half (31 intervals)
    zc_first = np.sum(signs[:31] * signs[1:32] < 0)
    f[6] = zc_first / 31.0
    # 7: zero crossing rate second half (31 intervals)
    zc_second = np.sum(signs[32:63] * signs[33:] < 0)
    f[7] = zc_second / 31.0
    # 8: energy difference (sum of squares) normalized by half-length
    energy_first = np.sum(x[:32] ** 2)
    energy_second = np.sum(x[32:] ** 2)
    f[8] = (energy_first - energy_second) / 32.0
    # 9: lag-1 autocorrelation (Pearson-like)
    x_lag = x[:-1]
    x_curr = x[1:]
    num = np.sum(x_lag * x_curr)
    den = np.sqrt(np.sum(x_lag ** 2) * np.sum(x_curr ** 2))
    f[9] = num / den if den > 0 else 0.0
    return f


def main():
    card = json.load(open(sys.argv[1]))
    # read training data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # convert bytes to float: (byte/255)*8 - 4
    X_float = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0

    # compute features for all samples
    X_feat = np.zeros((n, F), dtype=np.float32)
    for i in range(n):
        X_feat[i] = compute_features(X_float[i])

    # normalize features (mean, std) on training set
    feat_mean = X_feat.mean(axis=0)
    feat_std = X_feat.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    X_norm = (X_feat - feat_mean) / feat_std

    # initialize MLP weights
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # training loop (Adam)
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X_norm[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[a <= 0] = 0.0  # ReLU mask
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export weights
    out = struct.pack("<i", MAGIC)
    out += struct.pack("<3i", F, H, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += params[0].astype("<f4").tobytes()  # W1
    out += params[1].astype("<f4").tobytes()  # b1
    out += params[2].astype("<f4").tobytes()  # W2
    out += params[3].astype("<f4").tobytes()  # b2
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anommlp inference: ./infer weights.bin in.rec N */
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

/* compute 10 features from 64 float samples */
static void compute_features(const float *x, float *feat) {
    float mean = 0.0f, std = 0.0f, maxv = -1e9f, minv = 1e9f;
    for (int i = 0; i < 64; i++) {
        float v = x[i];
        mean += v;
        if (v > maxv) maxv = v;
        if (v < minv) minv = v;
    }
    mean /= 64.0f;
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        std += d * d;
    }
    std = sqrtf(std / 64.0f);

    float mean_first = 0.0f, mean_second = 0.0f;
    for (int i = 0; i < 32; i++) mean_first += x[i];
    for (int i = 32; i < 64; i++) mean_second += x[i];
    mean_first /= 32.0f;
    mean_second /= 32.0f;

    float max_diff = 0.0f;
    for (int i = 1; i < 64; i++) {
        float d = fabsf(x[i] - x[i-1]);
        if (d > max_diff) max_diff = d;
    }

    int zc_full = 0, zc_first = 0, zc_second = 0;
    for (int i = 1; i < 64; i++) {
        if ((x[i-1] >= 0 && x[i] < 0) || (x[i-1] < 0 && x[i] >= 0)) {
            zc_full++;
            if (i < 32) zc_first++;
            else if (i >= 33) zc_second++;
        }
    }

    float energy_first = 0.0f, energy_second = 0.0f;
    for (int i = 0; i < 32; i++) energy_first += x[i] * x[i];
    for (int i = 32; i < 64; i++) energy_second += x[i] * x[i];

    float num = 0.0f, den1 = 0.0f, den2 = 0.0f;
    for (int i = 1; i < 64; i++) {
        num += x[i-1] * x[i];
        den1 += x[i-1] * x[i-1];
        den2 += x[i] * x[i];
    }
    float acf1 = (den1 > 0 && den2 > 0) ? num / sqrtf(den1 * den2) : 0.0f;

    feat[0] = mean;
    feat[1] = std;
    feat[2] = maxv - minv;
    feat[3] = mean_first - mean_second;
    feat[4] = max_diff;
    feat[5] = zc_full / 63.0f;
    feat[6] = zc_first / 31.0f;
    feat[7] = zc_second / 31.0f;
    feat[8] = (energy_first - energy_second) / 32.0f;
    feat[9] = acf1;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 4) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    if (nw < 4 + 12) { fprintf(stderr, "bad weights size\n"); return 3; }
    int F = *(int32_t*)(wb + 4);
    int H = *(int32_t*)(wb + 8);
    int C = *(int32_t*)(wb + 12);
    if (F != 10 || H != 16 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }

    const float *feat_mean = (const float*)(wb + 16);
    const float *feat_std  = feat_mean + F;
    const float *W1 = feat_std + F;
    const float *b1 = W1 + F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + H * C;

    size_t expected = 16 + (size_t)F * 2 * 4 + (size_t)F * H * 4 + (size_t)H * 4 + (size_t)H * C * 4 + (size_t)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(F * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // convert bytes to float
        float samples[64];
        for (int j = 0; j < 64; j++) {
            samples[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }

        // compute features
        compute_features(samples, feat);

        // normalize
        for (int j = 0; j < F; j++) {
            feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        }

        // hidden layer: ReLU(feat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < F; j++) {
                sum += feat[j] * W1[j * H + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) {
                sum += hidden[h] * W2[h * C + c];
            }
            logits[c] = sum;
        }

        // argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```