```hypothesis
Family "stat-mlp": compute 14 statistical/spectral features (mean, std, min, max, range, mean/max abs diff, zero-crossings, autocorr lags 1-2, DFT magnitudes at bins 1-4) from each 64-byte window, normalize, and classify with a tiny MLP (16 ReLU units). This captures spike, level-shift, and frequency-change anomalies better than raw linear models while staying very fast (~200 multiply-adds/item). If dev accuracy does not beat label-linear by ≥0.5%, the feature set is insufficient.
```

```python
"""stat-mlp: statistical/spectral features + tiny MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
HIDDEN = 16
MAGIC = 0x53544D4C  # "STML"
DFT_BINS = [1, 2, 3, 4]  # DFT bins to use (1..4)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    x = X.astype(np.float32)
    feats = np.zeros((n, 14), dtype=np.float32)

    # 1-5: mean, std, min, max, range
    feats[:, 0] = x.mean(axis=1)
    feats[:, 1] = x.std(axis=1)
    feats[:, 2] = x.min(axis=1)
    feats[:, 3] = x.max(axis=1)
    feats[:, 4] = feats[:, 3] - feats[:, 2]

    # 6-7: mean/max absolute first difference
    diff = np.abs(x[:, 1:] - x[:, :-1])
    feats[:, 5] = diff.mean(axis=1)
    feats[:, 6] = diff.max(axis=1)

    # 8: zero crossings of (x - mean)
    xc = x - feats[:, 0:1]
    signs = np.sign(xc)
    zero_cross = ((signs[:, 1:] * signs[:, :-1]) < 0).sum(axis=1)
    feats[:, 7] = zero_cross.astype(np.float32)

    # 9-10: autocorrelation at lag 1 and 2
    std = feats[:, 1:2]
    std[std == 0] = 1.0
    xc_norm = xc / std
    feats[:, 8] = (xc_norm[:, :-1] * xc_norm[:, 1:]).mean(axis=1)
    feats[:, 9] = (xc_norm[:, :-2] * xc_norm[:, 2:]).mean(axis=1)

    # 11-14: DFT magnitudes at bins 1,2,3,4
    # Use numpy FFT for training (deterministic)
    fft = np.fft.rfft(x, axis=1)  # (n, 33)
    mag = np.abs(fft)
    for idx, b in enumerate(DFT_BINS):
        feats[:, 10 + idx] = mag[:, b]

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    # Compute features
    F = 14
    feats = compute_features(X)

    # Normalize features on training set
    f_mean = feats.mean(axis=0)
    f_std = feats.std(axis=0)
    f_std[f_std == 0] = 1.0
    Z = (feats - f_mean) / f_std
    Z = Z.astype(np.float32)

    n, d = Z.shape
    assert d == F

    # Initialize MLP weights
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (d, HIDDEN)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            # Forward
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2

            # Softmax gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)

            # Backward
            grad_W2 = h_relu.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[h <= 0] = 0  # ReLU mask
            grad_W1 = z.T @ gh + L2 * W1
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

    # Pack weights.bin
    out = struct.pack("<4i", MAGIC, F, HIDDEN, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* stat-mlp inference: ./infer weights.bin in.rec N
 * Features: 14 stats + DFT bins 1-4. MLP: 16 ReLU -> 2 logits.
 * Weights format: magic(0x53544D4C), F, H, C, f_mean[F], f_std[F], W1[F*H], b1[H], W2[H*C], b2[C] (all float32 LE). */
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

/* Hardcoded DFT basis for bins 1,2,3,4 (64 samples). cos_table[bin][n], sin_table[bin][n] */
static const float cos_table[4][64] = {
    { /* bin 1 */
        1.000000f, 0.995185f, 0.980785f, 0.956940f, 0.923880f, 0.881921f, 0.831470f, 0.773010f,
        0.707107f, 0.634393f, 0.555570f, 0.471397f, 0.382683f, 0.290285f, 0.195090f, 0.098017f,
        0.000000f, -0.098017f, -0.195090f, -0.290285f, -0.382683f, -0.471397f, -0.555570f, -0.634393f,
        -0.707107f, -0.773010f, -0.831470f, -0.881921f, -0.923880f, -0.956940f, -0.980785f, -0.995185f,
        -1.000000f, -0.995185f, -0.980785f, -0.956940f, -0.923880f, -0.881921f, -0.831470f, -0.773010f,
        -0.707107f, -0.634393f, -0.555570f, -0.471397f, -0.382683f, -0.290285f, -0.195090f, -0.098017f,
        -0.000000f, 0.098017f, 0.195090f, 0.290285f, 0.382683f, 0.471397f, 0.555570f, 0.634393f,
        0.707107f, 0.773010f, 0.831470f, 0.881921f, 0.923880f, 0.956940f, 0.980785f, 0.995185f
    },
    { /* bin 2 */
        1.000000f, 0.980785f, 0.923880f, 0.831470f, 0.707107f, 0.555570f, 0.382683f, 0.195090f,
        0.000000f, -0.195090f, -0.382683f, -0.555570f, -0.707107f, -0.831470f, -0.923880f, -0.980785f,
        -1.000000f, -0.980785f, -0.923880f, -0.831470f, -0.707107f, -0.555570f, -0.382683f, -0.195090f,
        -0.000000f, 0.195090f, 0.382683f, 0.555570f, 0.707107f, 0.831470f, 0.923880f, 0.980785f,
        1.000000f, 0.980785f, 0.923880f, 0.831470f, 0.707107f, 0.555570f, 0.382683f, 0.195090f,
        0.000000f, -0.195090f, -0.382683f, -0.555570f, -0.707107f, -0.831470f, -0.923880f, -0.980785f,
        -1.000000f, -0.980785f, -0.923880f, -0.831470f, -0.707107f, -0.555570f, -0.382683f, -0.195090f,
        -0.000000f, 0.195090f, 0.382683f, 0.555570f, 0.707107f, 0.831470f, 0.923880f, 0.980785f
    },
    { /* bin 3 */
        1.000000f, 0.956940f, 0.831470f, 0.634393f, 0.382683f, 0.098017f, -0.195090f, -0.471397f,
        -0.707107f, -0.881921f, -0.980785f, -0.995185f, -0.923880f, -0.773010f, -0.555570f, -0.290285f,
        0.000000f, 0.290285f, 0.555570f, 0.773010f, 0.923880f, 0.995185f, 0.980785f, 0.881921f,
        0.707107f, 0.471397f, 0.195090f, -0.098017f, -0.382683f, -0.634393f, -0.831470f, -0.956940f,
        -1.000000f, -0.956940f, -0.831470f, -0.634393f, -0.382683f, -0.098017f, 0.195090f, 0.471397f,
        0.707107f, 0.881921f, 0.980785f, 0.995185f, 0.923880f, 0.773010f, 0.555570f, 0.290285f,
        -0.000000f, -0.290285f, -0.555570f, -0.773010f, -0.923880f, -0.995185f, -0.980785f, -0.881921f,
        -0.707107f, -0.471397f, -0.195090f, 0.098017f, 0.382683f, 0.634393f, 0.831470f, 0.956940f
    },
    { /* bin 4 */
        1.000000f, 0.923880f, 0.707107f, 0.382683f, 0.000000f, -0.382683f, -0.707107f, -0.923880f,
        -1.000000f, -0.923880f, -0.707107f, -0.382683f, -0.000000f, 0.382683f, 0.707107f, 0.923880f,
        1.000000f, 0.923880f, 0.707107f, 0.382683f, 0.000000f, -0.382683f, -0.707107f, -0.923880f,
        -1.000000f, -0.923880f, -0.707107f, -0.382683f, -0.000000f, 0.382683f, 0.707107f, 0.923880f,
        1.000000f, 0.923880f, 0.707107f, 0.382683f, 0.000000f, -0.382683f, -0.707107f, -0.923880f,
        -1.000000f, -0.923880f, -0.707107f, -0.382683f, -0.000000f, 0.382683f, 0.707107f, 0.923880f,
        1.000000f, 0.923880f, 0.707107f, 0.382683f, 0.000000f, -0.382683f, -0.707107f, -0.923880f,
        -1.000000f, -0.923880f, -0.707107f, -0.382683f, -0.000000f, 0.382683f, 0.707107f, 0.923880f
    }
};
static const float sin_table[4][64] = {
    { /* bin 1 */
        0.000000f, 0.098017f, 0.195090f, 0.290285f, 0.382683f, 0.471397f, 0.555570f, 0.634393f,
        0.707107f, 0.773010f, 0.831470f, 0.881921f, 0.923880f, 0.956940f, 0.980785f, 0.995185f,
        1.000000f, 0.995185f, 0.980785f, 0.956940f, 0.923880f, 0.881921f, 0.831470f, 0.773010f,
        0.707107f, 0.634393f, 0.555570f, 0.471397f, 0.382683f, 0.290285f, 0.195090f, 0.098017f,
        0.000000f, -0.098017f, -0.195090f, -0.290285f, -0.382683f, -0.471397f, -0.555570f, -0.634393f,
        -0.707107f, -0.773010f, -0.831470f, -0.881921f, -0.923880f, -0.956940f, -0.980785f, -0.995185f,
        -1.000000f, -0.995185f, -0.980785f, -0.956940f, -0.923880f, -0.881921f, -0.831470f, -0.773010f,
        -0.707107f, -0.634393f, -0.555570f, -0.471397f, -0.382683f, -0.290285f, -0.195090f, -0.098017f
    },
    { /* bin 2 */
        0.000000f, 0.195090f, 0.382683f, 0.555570f, 0.707107f, 0.831470f, 0.923880f, 0.980785f,
        1.000000f, 0.980785f, 0.923880f, 0.831470f, 0.707107f, 0.555570f, 0.382683f, 0.195090f,
        0.000000f, -0.195090f, -0.382683f, -0.555570f, -0.707107f, -0.831470f, -0.923880f, -0.980785f,
        -1.000000f, -0.980785f, -0.923880f, -0.831470f, -0.707107f, -0.555570f, -0.382683f, -0.195090f,
        -0.000000f, 0.195090f, 0.382683f, 0.555570f, 0.707107f, 0.831470f, 0.923880f, 0.980785f,
        1.000000f, 0.980785f, 0.923880f, 0.831470f, 0.707107f, 0.555570f, 0.382683f, 0.195090f,
        0.000000f, -0.195090f, -0.382683f, -0.555570f, -0.707107f, -0.831470f, -0.923880f, -0.980785f,
        -1.000000f, -0.980785f, -0.923880f, -0.831470f, -0.707107f, -0.555570f, -0.382683f, -0.195090f
    },
    { /* bin 3 */
        0.000000f, 0.290285f, 0.555570f, 0.773010f, 0.923880f, 0.995185f, 0.980785f, 0.881921f,
        0.707107f, 0.471397f, 0.195090f, -0.098017f, -0.382683f, -0.634393f, -0.831470f, -0.956940f,
        -1.000000f, -0.956940f, -0.831470f, -0.634393f, -0.382683f, -0.098017f, 0.195090f, 0.471397f,
        0.707107f, 0.881921f, 0.980785f, 0.995185f, 0.923880f, 0.773010f, 0.555570f, 0.290285f,
        0.000000f, -0.290285f, -0.555570f, -0.773010f, -0.923880f, -0.995185f, -0.980785f, -0.881921f,
        -0.707107f, -0.471397f, -0.195090f, 0.098017f, 0.382683f, 0.634393f, 0.831470f, 0.956940f,
        1.000000f, 0.956940f, 0.831470f, 0.634393f, 0.382683f, 0.098017f, -0.195090f, -0.471397f,
        -0.707107f, -0.881921f, -0.980785f, -0.995185f, -0.923880f, -0.773010f, -0.555570f, -0.290285f
    },
    { /* bin 4 */
        0.000000f, 0.382683f, 0.707107f, 0.923880f, 1.000000f, 0.923880f, 0.707107f, 0.382683f,
        0.000000f, -0.382683f, -0.707107f, -0.923880f, -1.000000f, -0.923880f, -0.707107f, -0.382683f,
        -0.000000f, 0.382683f, 0.707107f, 0.923880f, 1.000000f, 0.923880f, 0.707107f, 0.382683f,
        0.000000f, -0.382683f, -0.707107f, -0.923880f, -1.000000f, -0.923880f, -0.707107f, -0.382683f,
        -0.000000f, 0.382683f, 0.707107f, 0.923880f, 1.000000f, 0.923880f, 0.707107f, 0.382683f,
        0.000000f, -0.382683f, -0.707107f, -0.923880f, -1.000000f, -0.923880f, -0.707107f, -0.382683f,
        -0.000000f, 0.382683f, 0.707107f, 0.923880f, 1.000000f, 0.923880f, 0.707107f, 0.382683f,
        0.000000f, -0.382683f, -0.707107f, -0.923880f, -1.000000f, -0.923880f, -0.707107f, -0.382683f
    }
};

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x53544D4C) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 14 || H != 16 || C != 2) { fprintf(stderr, "unexpected model dims\n"); return 3; }
    size_t expected = 16 + 4L * (2L * F + (long)F * H + H + (long)H * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *f_mean = (const float *)(hd + 4);
    const float *f_std = f_mean + F;
    const float *W1 = f_std + F;
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(F * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* Convert to float */
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        /* 1-5: mean, std, min, max, range */
        float mean = 0.0f;
        for (int j = 0; j < 64; j++) mean += xf[j];
        mean /= 64.0f;
        float var = 0.0f, minv = xf[0], maxv = xf[0];
        for (int j = 0; j < 64; j++) {
            float d = xf[j] - mean;
            var += d * d;
            if (xf[j] < minv) minv = xf[j];
            if (xf[j] > maxv) maxv = xf[j];
        }
        float std = sqrtf(var / 64.0f);
        feat[0] = mean;
        feat[1] = std;
        feat[2] = minv;
        feat[3] = maxv;
        feat[4] = maxv - minv;

        /* 6-7: mean/max absolute first difference */
        float mad_sum = 0.0f, mad_max = 0.0f;
        for (int j = 1; j < 64; j++) {
            float d = fabsf(xf[j] - xf[j-1]);
            mad_sum += d;
            if (d > mad_max) mad_max = d;
        }
        feat[5] = mad_sum / 63.0f;
        feat[6] = mad_max;

        /* 8: zero crossings of (x - mean) */
        int zc = 0;
        float prev = xf[0] - mean;
        for (int j = 1; j < 64; j++) {
            float cur = xf[j] - mean;
            if (prev * cur < 0) zc++;
            prev = cur;
        }
        feat[7] = (float)zc;

        /* 9-10: autocorr lag 1, 2 */
        if (std == 0.0f) std = 1.0f;
        float ac1 = 0.0f, ac2 = 0.0f;
        for (int j = 1; j < 64; j++) ac1 += (xf[j] - mean) * (xf[j-1] - mean);
        for (int j = 2; j < 64; j++) ac2 += (xf[j] - mean) * (xf[j-2] - mean);
        feat[8] = ac1 / (63.0f * std * std);
        feat[9] = ac2 / (62.0f * std * std);

        /* 11-14: DFT magnitudes at bins 1-4 */
        for (int b = 0; b < 4; b++) {
            float re = 0.0f, im = 0.0f;
            for (int j = 0; j < 64; j++) {
                re += xf[j] * cos_table[b][j];
                im += xf[j] * sin_table[b][j];
            }
            feat[10 + b] = sqrtf(re*re + im*im);
        }

        /* Normalize features */
        for (int j = 0; j < F; j++) {
            feat[j] = (feat[j] - f_mean[j]) / f_std[j];
        }

        /* MLP forward: hidden = ReLU(feat @ W1 + b1) */
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < F; j++) sum += feat[j] * W1[(long)j * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        /* logits = hidden @ W2 + b2 */
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        /* Argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```