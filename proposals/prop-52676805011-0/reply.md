```hypothesis
Family "anomlp": 16 handcrafted time-series features (mean, variance, differences, autocorrelation, etc.) fed into a 1-hidden-layer MLP (16 ReLU units). Captures spike, level-shift, and frequency-change anomalies better than raw-byte linear models. Should beat label-linear accuracy with ~1k ops/item. Failure: if features are insufficiently discriminative or MLP overfits.
```

```python
import json, math, struct, sys
import numpy as np

# deterministic settings
SEED = 12345
HIDDEN = 16
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
NUM_FEATURES = 16
NUM_CLASSES = 2

rng = np.random.default_rng(SEED)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(window):  # window: uint8[64]
    x = window.astype(np.float32)
    feats = np.zeros(NUM_FEATURES, dtype=np.float32)
    feats[0] = x.mean()
    feats[1] = x.std()
    feats[2] = x.max()
    feats[3] = x.min()
    feats[4] = feats[2] - feats[3]
    diff1 = x[1:] - x[:-1]                 # len 63
    feats[5] = np.abs(diff1).mean()
    feats[6] = diff1.std()
    feats[7] = diff1.max()
    feats[8] = diff1.min()
    diff2 = x[2:] - 2*x[1:-1] + x[:-2]     # len 62
    feats[9] = np.abs(diff2).mean()
    signs = np.sign(diff1)
    zc = np.sum(signs[1:] != signs[:-1])
    feats[10] = zc / 62.0
    feats[11] = x[:32].mean() - x[32:].mean()
    x_norm = x - x.mean()
    var = np.sum(x_norm**2)
    if var > 0:
        feats[12] = np.sum(x_norm[:-1] * x_norm[1:]) / var
        feats[13] = np.sum(x_norm[:-2] * x_norm[2:]) / var
    else:
        feats[12] = 0.0
        feats[13] = 0.0
    feats[14] = np.sum(diff1**2)
    feats[15] = np.max(np.abs(x - x.mean()))
    return feats

def softmax_cross_entropy_grad(logits, y):
    # logits: (B, C), y: (B,)
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B

def main():
    card = json.load(open(sys.argv[1]))
    # read training data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # compute features
    X_feat = np.zeros((n, NUM_FEATURES), dtype=np.float32)
    for i in range(n):
        X_feat[i] = compute_features(X_bytes[i])

    # standardize features
    feat_mean = X_feat.mean(axis=0)
    feat_std = X_feat.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    X = (X_feat - feat_mean) / feat_std

    # initialize MLP weights
    W1 = (rng.uniform(-1, 1, (NUM_FEATURES, HIDDEN)) * math.sqrt(6.0 / NUM_FEATURES)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, NUM_CLASSES)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(NUM_CLASSES, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # training loop
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]
            y_batch = y[idx]

            # forward
            h = x_batch @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2

            # gradient
            g = softmax_cross_entropy_grad(logits, y_batch)          # (B, C)
            gh = (g @ W2.T) * (h > 0)                                # (B, H)
            grads = [
                x_batch.T @ gh + L2 * W1,                            # (F, H)
                gh.sum(axis=0),                                      # (H,)
                h_relu.T @ g + L2 * W2,                              # (H, C)
                g.sum(axis=0)                                        # (C,)
            ]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # save weights
    # magic "ANOM" = 0x414E4F4D
    header = struct.pack("<4i", 0x414E4F4D, NUM_FEATURES, HIDDEN, NUM_CLASSES)
    body = (
        feat_mean.astype("<f4").tobytes() +
        feat_std.astype("<f4").tobytes() +
        W1.astype("<f4").tobytes() +
        b1.astype("<f4").tobytes() +
        W2.astype("<f4").tobytes() +
        b2.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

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

static void compute_features(const unsigned char *win, float *feat) {
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (float)win[i];

    float sum = 0.0f, sum2 = 0.0f;
    float maxv = x[0], minv = x[0];
    for (int i = 0; i < 64; i++) {
        sum += x[i];
        sum2 += x[i] * x[i];
        if (x[i] > maxv) maxv = x[i];
        if (x[i] < minv) minv = x[i];
    }
    float mean = sum / 64.0f;
    float var = sum2 / 64.0f - mean * mean;
    float std = var > 0 ? sqrtf(var) : 0.0f;

    feat[0] = mean;
    feat[1] = std;
    feat[2] = maxv;
    feat[3] = minv;
    feat[4] = maxv - minv;

    float diff1[63];
    float sum_abs_diff1 = 0.0f, sum_diff1 = 0.0f, sum_diff1_sq = 0.0f;
    float max_diff1 = diff1[0], min_diff1 = diff1[0];
    for (int i = 0; i < 63; i++) {
        diff1[i] = x[i+1] - x[i];
        sum_abs_diff1 += fabsf(diff1[i]);
        sum_diff1 += diff1[i];
        sum_diff1_sq += diff1[i] * diff1[i];
        if (diff1[i] > max_diff1) max_diff1 = diff1[i];
        if (diff1[i] < min_diff1) min_diff1 = diff1[i];
    }
    feat[5] = sum_abs_diff1 / 63.0f;
    float mean_diff1 = sum_diff1 / 63.0f;
    float var_diff1 = sum_diff1_sq / 63.0f - mean_diff1 * mean_diff1;
    feat[6] = var_diff1 > 0 ? sqrtf(var_diff1) : 0.0f;
    feat[7] = max_diff1;
    feat[8] = min_diff1;

    float diff2[62];
    float sum_abs_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        diff2[i] = x[i+2] - 2*x[i+1] + x[i];
        sum_abs_diff2 += fabsf(diff2[i]);
    }
    feat[9] = sum_abs_diff2 / 62.0f;

    int zc = 0;
    for (int i = 1; i < 63; i++) {
        float s1 = (diff1[i-1] > 0) - (diff1[i-1] < 0);
        float s2 = (diff1[i] > 0) - (diff1[i] < 0);
        if (s1 != s2) zc++;
    }
    feat[10] = zc / 62.0f;

    float sum_first = 0.0f, sum_second = 0.0f;
    for (int i = 0; i < 32; i++) sum_first += x[i];
    for (int i = 32; i < 64; i++) sum_second += x[i];
    feat[11] = sum_first/32.0f - sum_second/32.0f;

    float x_norm[64];
    for (int i = 0; i < 64; i++) x_norm[i] = x[i] - mean;
    float var_x = 0.0f;
    for (int i = 0; i < 64; i++) var_x += x_norm[i] * x_norm[i];
    if (var_x > 0) {
        float ac1 = 0.0f, ac2 = 0.0f;
        for (int i = 0; i < 63; i++) ac1 += x_norm[i] * x_norm[i+1];
        for (int i = 0; i < 62; i++) ac2 += x_norm[i] * x_norm[i+2];
        feat[12] = ac1 / var_x;
        feat[13] = ac2 / var_x;
    } else {
        feat[12] = 0.0f;
        feat[13] = 0.0f;
    }

    feat[14] = sum_diff1_sq;

    float max_abs_dev = 0.0f;
    for (int i = 0; i < 64; i++) {
        float dev = fabsf(x[i] - mean);
        if (dev > max_abs_dev) max_abs_dev = dev;
    }
    feat[15] = max_abs_dev;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 16 || H != 16 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    size_t expected = 16 + 4L*(F + F + F*H + H + H*C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(hd + 4);
    const float *feat_mean = ptr; ptr += F;
    const float *feat_std  = ptr; ptr += F;
    const float *W1 = ptr; ptr += F * H;
    const float *b1 = ptr; ptr += H;
    const float *W2 = ptr; ptr += H * C;
    const float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float feat[16];
    float hidden[16];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        compute_features(xi, feat);

        for (int j = 0; j < F; j++) {
            feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        }

        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int j = 0; j < F; j++) acc += feat[j] * W1[j * H + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }

        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[h * C + c];
            logits[c] = acc;
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```