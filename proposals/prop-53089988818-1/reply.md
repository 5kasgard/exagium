```hypothesis
This family extracts 19 handcrafted features from the 64-byte quantized sinusoid window (statistics, differences, zero‑crossings, autocorrelation, spike/level‑shift/frequency‑change indicators) and classifies with a small 1‑hidden‑layer MLP (16 ReLU units). It should capture the three anomaly types better than per‑byte linear models while remaining extremely fast at inference. If dev accuracy is below 0.975 or inference cost exceeds 10k instructions/item, the feature set or model size is insufficient.
```

```python
import json, math, struct, sys

import numpy as np

# ------------------------------------------------------------
# Feature extraction (float32 throughout)
# ------------------------------------------------------------
def extract_features(x_bytes: np.ndarray) -> np.ndarray:
    """x_bytes: uint8 array of length 64 -> float32 feature vector of length 19."""
    # dequantize exactly as in C: (byte/255)*8 - 4  in float32
    scale = np.float32(8.0 / 255.0)
    x = x_bytes.astype(np.float32) * scale - np.float32(4.0)

    feats = np.empty(19, dtype=np.float32)

    # 0: mean
    mean = x.mean()
    feats[0] = mean
    # 1: std (population)
    feats[1] = x.std()
    # 2: min
    feats[2] = x.min()
    # 3: max
    feats[3] = x.max()
    # 4: range
    feats[4] = feats[3] - feats[2]
    # 5: mean absolute value
    feats[5] = np.abs(x).mean()

    # first differences
    diff1 = x[1:] - x[:-1]                 # length 63
    feats[6] = np.abs(diff1).mean()        # mean |diff1|
    feats[7] = np.abs(diff1).max()         # max |diff1|
    feats[8] = diff1.std()                 # std diff1

    # second differences
    diff2 = diff1[1:] - diff1[:-1]         # length 62
    feats[9] = np.abs(diff2).mean()        # mean |diff2|
    feats[10] = np.abs(diff2).max()        # max |diff2|

    # zero crossings of demeaned signal
    xc = x - mean
    zc_x = np.sum((xc[:-1] * xc[1:]) < 0)
    feats[11] = np.float32(zc_x)

    # zero crossings of first difference
    zc_d1 = np.sum((diff1[:-1] * diff1[1:]) < 0)
    feats[12] = np.float32(zc_d1)

    # autocorrelation lag 1 and 2
    denom = np.sum(xc * xc) + np.float32(1e-8)
    ac1 = np.sum(xc[:-1] * xc[1:]) / denom
    ac2 = np.sum(xc[:-2] * xc[2:]) / denom
    feats[13] = ac1
    feats[14] = ac2

    # energy
    feats[15] = np.sum(x * x)

    # spike count: |x - mean| > 3*std
    spike_thresh = np.float32(3.0) * feats[1]
    feats[16] = np.float32(np.sum(np.abs(x - mean) > spike_thresh))

    # level shift: |mean(first_half) - mean(second_half)|
    half = 32
    feats[17] = np.abs(x[:half].mean() - x[half:].mean())

    # frequency change: |zero_crossings(first_half) - zero_crossings(second_half)|
    xc1 = x[:half] - x[:half].mean()
    xc2 = x[half:] - x[half:].mean()
    zc1 = np.sum((xc1[:-1] * xc1[1:]) < 0)
    zc2 = np.sum((xc2[:-1] * xc2[1:]) < 0)
    feats[18] = np.float32(np.abs(zc1 - zc2))

    return feats


# ------------------------------------------------------------
# Record I/O (same as example)
# ------------------------------------------------------------
def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


# ------------------------------------------------------------
# Training
# ------------------------------------------------------------
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
H = 16  # hidden units


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2

    # load raw bytes
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # extract features for all training samples
    F = 19
    X_feat = np.empty((n, F), dtype=np.float32)
    for i in range(n):
        X_feat[i] = extract_features(X_bytes[i])

    rng = np.random.default_rng(SEED)

    # He-ish initialization for ReLU
    W1 = (rng.uniform(-1, 1, (F, H)) * np.float32(math.sqrt(6.0 / F))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * np.float32(math.sqrt(6.0 / H))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X_feat[idx], y[idx]

            # forward
            a = z @ W1 + b1                 # (B, H)
            h = np.maximum(a, 0, dtype=np.float32)
            logits = h @ W2 + b2            # (B, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)   # (B, C)

            # backprop
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh *= (a > 0).astype(np.float32)   # ReLU mask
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

    # --------------------------------------------------------
    # Export weights
    # --------------------------------------------------------
    magic = 0x414E4F46  # "ANOF"
    header = struct.pack("<4i", magic, F, H, C)
    # order: W1 (F*H), b1 (H), W2 (H*C), b2 (C)  all float32 little-endian
    body = (W1.astype("<f4").tobytes() +
            b1.astype("<f4").tobytes() +
            W2.astype("<f4").tobytes() +
            b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Anomaly feature MLP: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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

/* Compute 19 features from 64 uint8 samples into feat[19] (float32). */
static void compute_features(const unsigned char *x, float *feat) {
    const float scale = 8.0f / 255.0f;
    float vals[64];
    for (int i = 0; i < 64; i++) vals[i] = x[i] * scale - 4.0f;

    /* mean, std, min, max, range, mean_abs */
    float mean = 0.0f, minv = vals[0], maxv = vals[0], mean_abs = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = vals[i];
        mean += v;
        mean_abs += fabsf(v);
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
    }
    mean /= 64.0f;
    mean_abs /= 64.0f;
    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = vals[i] - mean;
        var += d * d;
    }
    float std = sqrtf(var / 64.0f);

    feat[0] = mean;
    feat[1] = std;
    feat[2] = minv;
    feat[3] = maxv;
    feat[4] = maxv - minv;
    feat[5] = mean_abs;

    /* first differences */
    float diff1[63];
    float mean_abs_d1 = 0.0f, max_abs_d1 = 0.0f, var_d1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = vals[i+1] - vals[i];
        diff1[i] = d;
        float ad = fabsf(d);
        mean_abs_d1 += ad;
        if (ad > max_abs_d1) max_abs_d1 = ad;
    }
    mean_abs_d1 /= 63.0f;
    float mean_d1 = 0.0f;
    for (int i = 0; i < 63; i++) mean_d1 += diff1[i];
    mean_d1 /= 63.0f;
    for (int i = 0; i < 63; i++) {
        float d = diff1[i] - mean_d1;
        var_d1 += d * d;
    }
    float std_d1 = sqrtf(var_d1 / 63.0f);

    feat[6] = mean_abs_d1;
    feat[7] = max_abs_d1;
    feat[8] = std_d1;

    /* second differences */
    float diff2[62];
    float mean_abs_d2 = 0.0f, max_abs_d2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d = diff1[i+1] - diff1[i];
        diff2[i] = d;
        float ad = fabsf(d);
        mean_abs_d2 += ad;
        if (ad > max_abs_d2) max_abs_d2 = ad;
    }
    mean_abs_d2 /= 62.0f;
    feat[9] = mean_abs_d2;
    feat[10] = max_abs_d2;

    /* zero crossings of demeaned signal */
    int zc_x = 0;
    for (int i = 0; i < 63; i++) {
        float p = vals[i] - mean;
        float q = vals[i+1] - mean;
        if (p * q < 0.0f) zc_x++;
    }
    feat[11] = (float)zc_x;

    /* zero crossings of first difference */
    int zc_d1 = 0;
    for (int i = 0; i < 62; i++) {
        if (diff1[i] * diff1[i+1] < 0.0f) zc_d1++;
    }
    feat[12] = (float)zc_d1;

    /* autocorrelation lag 1 and 2 */
    float denom = var + 1e-8f;
    float ac1 = 0.0f, ac2 = 0.0f;
    for (int i = 0; i < 63; i++) ac1 += (vals[i] - mean) * (vals[i+1] - mean);
    for (int i = 0; i < 62; i++) ac2 += (vals[i] - mean) * (vals[i+2] - mean);
    feat[13] = ac1 / denom;
    feat[14] = ac2 / denom;

    /* energy */
    float energy = 0.0f;
    for (int i = 0; i < 64; i++) energy += vals[i] * vals[i];
    feat[15] = energy;

    /* spike count */
    float spike_thresh = 3.0f * std;
    int spike_cnt = 0;
    for (int i = 0; i < 64; i++) if (fabsf(vals[i] - mean) > spike_thresh) spike_cnt++;
    feat[16] = (float)spike_cnt;

    /* level shift */
    float mean1 = 0.0f, mean2 = 0.0f;
    for (int i = 0; i < 32; i++) mean1 += vals[i];
    for (int i = 32; i < 64; i++) mean2 += vals[i];
    mean1 /= 32.0f; mean2 /= 32.0f;
    feat[17] = fabsf(mean1 - mean2);

    /* frequency change: zero crossings difference between halves */
    int zc1 = 0, zc2 = 0;
    for (int i = 0; i < 31; i++) {
        float p = vals[i] - mean1;
        float q = vals[i+1] - mean1;
        if (p * q < 0.0f) zc1++;
    }
    for (int i = 32; i < 63; i++) {
        float p = vals[i] - mean2;
        float q = vals[i+1] - mean2;
        if (p * q < 0.0f) zc2++;
    }
    feat[18] = (float)abs(zc1 - zc2);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (C != 2 || F != 19 || H != 16) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16 + 4L * ((long)F * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W1 = (const float *)(hd + 4);
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        compute_features(xi, feat);

        /* hidden = ReLU(feat @ W1 + b1) */
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int f = 0; f < F; f++) sum += feat[f] * W1[(long)f * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        /* logits = hidden @ W2 + b2 */
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }

        /* argmax */
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```