```hypothesis
We propose a new family "label-anomfeat" that extracts 13 hand-crafted time-series features from each 64-sample window and classifies with a small MLP (16 hidden ReLU units). The features capture statistical properties (mean, variance, range), first/second difference statistics (mean, max, zero-crossings), and autocorrelation, which are known to be effective for spike, level-shift, and frequency-change anomalies in sinusoids. The MLP adds non-linear decision boundaries while keeping inference fast (≈13*16 + 16*2 = 240 multiply-adds per item). If dev accuracy does not exceed label-linear by at least 0.5%, the feature set is insufficient.
```

```python
"""label-anomfeat: hand-crafted features + small MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy + stdlib only."""
import json, math, struct, sys

import numpy as np

# MLP architecture
F = 13          # number of hand-crafted features
H = 16          # hidden units (ReLU)
C = 2           # classes

# Training hyperparameters (same as label-linear)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # "ANOM" in little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(x):  # x: uint8 array of length 64
    xf = x.astype(np.float32)          # work in float32 to match C
    n = len(xf)
    # basic stats
    mean = xf.mean()
    std = xf.std()
    xmax = xf.max()
    xmin = xf.min()
    rng = xmax - xmin
    # first differences
    diff = xf[1:] - xf[:-1]            # length 63
    abs_diff = np.abs(diff)
    mean_abs_diff = abs_diff.mean()
    max_abs_diff = abs_diff.max()
    mean_diff = diff.mean()
    std_diff = diff.std()
    # zero-crossing rate of diff
    sign = np.sign(diff)
    zc = np.sum((sign[:-1] * sign[1:]) < 0)
    zcr = zc / 63.0
    # autocorrelation at lag 1
    xc = xf - mean
    denom = np.sum(xc * xc)
    if denom > 0:
        acf1 = np.sum(xc[:-1] * xc[1:]) / denom
    else:
        acf1 = 0.0
    # second differences
    diff2 = diff[1:] - diff[:-1]       # length 62
    abs_diff2 = np.abs(diff2)
    mean_abs_diff2 = abs_diff2.mean()
    max_abs_diff2 = abs_diff2.max()
    return np.array([mean, std, xmax, xmin, rng,
                     mean_abs_diff, max_abs_diff, mean_diff, std_diff,
                     zcr, acf1, mean_abs_diff2, max_abs_diff2], dtype=np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Feature extraction
    Feat = np.stack([extract_features(X_bytes[i]) for i in range(n)])
    # Normalize features (per feature)
    f_mean = Feat.mean(axis=0)
    f_std = Feat.std(axis=0)
    f_std[f_std == 0] = 1.0
    Feat = (Feat - f_mean) / f_std

    rng = np.random.default_rng(SEED)
    # Xavier initialization
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Feat[idx], y[idx]
            # Forward
            h = xb @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            g = softmax_grad(logits, yb)
            # Backward
            gW2 = h_relu.T @ g + L2 * W2
            gb2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[h <= 0] = 0.0
            gW1 = xb.T @ gh + L2 * W1
            gb1 = gh.sum(axis=0)
            grads = [gW1, gb1, gW2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, F, H, C; f_mean[F], f_std[F]; W1, b1, W2, b2 (all float32 little-endian)
    out = struct.pack("<4i", MAGIC, F, H, C)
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
/* label-anomfeat inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0/1). */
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

/* Compute 13 features from 64 uint8 samples into float out[13] */
static void compute_features(const unsigned char *x, float *out) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];

    float sum = 0.0f, sum_sq = 0.0f;
    float xmax = xf[0], xmin = xf[0];
    for (int i = 0; i < 64; i++) {
        sum += xf[i];
        sum_sq += xf[i] * xf[i];
        if (xf[i] > xmax) xmax = xf[i];
        if (xf[i] < xmin) xmin = xf[i];
    }
    float mean = sum / 64.0f;
    float var = sum_sq / 64.0f - mean * mean;
    float std = var > 0.0f ? sqrtf(var) : 0.0f;
    float rng = xmax - xmin;

    /* first differences */
    float diff[63];
    float sum_abs_diff = 0.0f, max_abs_diff = 0.0f, sum_diff = 0.0f, sum_diff_sq = 0.0f;
    for (int i = 0; i < 63; i++) {
        diff[i] = xf[i+1] - xf[i];
        float ad = fabsf(diff[i]);
        sum_abs_diff += ad;
        if (ad > max_abs_diff) max_abs_diff = ad;
        sum_diff += diff[i];
        sum_diff_sq += diff[i] * diff[i];
    }
    float mean_abs_diff = sum_abs_diff / 63.0f;
    float mean_diff = sum_diff / 63.0f;
    float var_diff = sum_diff_sq / 63.0f - mean_diff * mean_diff;
    float std_diff = var_diff > 0.0f ? sqrtf(var_diff) : 0.0f;

    /* zero-crossing rate of diff */
    int zc = 0;
    for (int i = 0; i < 62; i++) {
        float s1 = (diff[i] > 0) - (diff[i] < 0);
        float s2 = (diff[i+1] > 0) - (diff[i+1] < 0);
        if (s1 * s2 < 0) zc++;
    }
    float zcr = zc / 63.0f;

    /* autocorrelation at lag 1 */
    float num_acf = 0.0f, den_acf = 0.0f;
    for (int i = 0; i < 63; i++) {
        float xc1 = xf[i] - mean;
        float xc2 = xf[i+1] - mean;
        num_acf += xc1 * xc2;
        den_acf += xc1 * xc1;
    }
    float acf1 = (den_acf > 0.0f) ? num_acf / den_acf : 0.0f;

    /* second differences */
    float diff2[62];
    float sum_abs_diff2 = 0.0f, max_abs_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        diff2[i] = diff[i+1] - diff[i];
        float ad2 = fabsf(diff2[i]);
        sum_abs_diff2 += ad2;
        if (ad2 > max_abs_diff2) max_abs_diff2 = ad2;
    }
    float mean_abs_diff2 = sum_abs_diff2 / 62.0f;

    out[0] = mean;
    out[1] = std;
    out[2] = xmax;
    out[3] = xmin;
    out[4] = rng;
    out[5] = mean_abs_diff;
    out[6] = max_abs_diff;
    out[7] = mean_diff;
    out[8] = std_diff;
    out[9] = zcr;
    out[10] = acf1;
    out[11] = mean_abs_diff2;
    out[12] = max_abs_diff2;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 13 || H != 16 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }

    /* expected size: 16 + 4*(F + F + F*H + H + H*C + C) */
    long expected = 16 + 4L * (F + F + F*H + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *f_mean = ptr; ptr += F;
    const float *f_std  = ptr; ptr += F;
    const float *W1 = ptr; ptr += F * H;
    const float *b1 = ptr; ptr += H;
    const float *W2 = ptr; ptr += H * C;
    const float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[13], norm_feat[13], hidden[16], logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < F; j++) norm_feat[j] = (feat[j] - f_mean[j]) / f_std[j];

        /* hidden layer: ReLU(norm_feat * W1 + b1) */
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < F; j++) sum += norm_feat[j] * W1[j * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        /* output layer */
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
            logits[c] = sum;
        }
        out_byte = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```