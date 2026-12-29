```hypothesis
The feat-statmlp family computes 10 handcrafted statistical features (mean, std, max, min, diff statistics, lag-1 autocorrelation, spike proportions, zero-crossing rate) from each 64-byte window and feeds them into a tiny one-hidden-layer MLP (16 ReLU units). This captures the temporal anomalies (spikes, level shifts, frequency changes) more effectively than per-byte linear models while keeping inference extremely cheap (only 10 features and a 10×16×2 MLP). If dev accuracy does not exceed label-linear by at least 0.5%, the feature set is insufficient.
```

```python
"""feat-statmlp: statistical features + tiny MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

HIDDEN = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46454154  # "FEAT"
VERSION = 1
NUM_FEATURES = 10
NUM_CLASSES = 2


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
    feats = np.zeros((n, NUM_FEATURES), dtype=np.float32)
    # 0: mean
    feats[:, 0] = x.mean(axis=1)
    # 1: std
    feats[:, 1] = x.std(axis=1)
    # 2: max
    feats[:, 2] = x.max(axis=1)
    # 3: min
    feats[:, 3] = x.min(axis=1)
    # differences
    diff = x[:, 1:] - x[:, :-1]  # (n, 63)
    # 4: max diff
    feats[:, 4] = diff.max(axis=1)
    # 5: min diff
    feats[:, 5] = diff.min(axis=1)
    # 6: mean absolute diff
    feats[:, 6] = np.abs(diff).mean(axis=1)
    # 7: lag-1 autocorrelation
    x1 = x[:, 1:]
    x0 = x[:, :-1]
    mu1 = x1.mean(axis=1, keepdims=True)
    mu0 = x0.mean(axis=1, keepdims=True)
    std1 = x1.std(axis=1, keepdims=True)
    std0 = x0.std(axis=1, keepdims=True)
    cov = ((x1 - mu1) * (x0 - mu0)).mean(axis=1)
    feats[:, 7] = cov / (std1[:, 0] * std0[:, 0] + 1e-8)
    # 8: proportion above mean + 2*std
    thresh_high = feats[:, 0] + 2 * feats[:, 1]
    feats[:, 8] = (x > thresh_high[:, None]).mean(axis=1)
    # 9: proportion below mean - 2*std
    thresh_low = feats[:, 0] - 2 * feats[:, 1]
    feats[:, 9] = (x < thresh_low[:, None]).mean(axis=1)
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # compute features
    feats = compute_features(X_bytes)

    # normalize features using training set statistics
    feat_mean = feats.mean(axis=0).astype(np.float32)
    feat_std = feats.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    feats_norm = (feats - feat_mean) / feat_std

    # MLP: input -> hidden (ReLU) -> output
    rng = np.random.default_rng(SEED)
    k = NUM_FEATURES
    H = HIDDEN
    C = NUM_CLASSES
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = feats_norm[idx], y[idx]
            # forward
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            g = softmax_grad(logits, yy)
            # backward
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

    # pack weights
    # header: magic, version, num_features, hidden, num_classes
    header = struct.pack("<5i", MAGIC, VERSION, NUM_FEATURES, HIDDEN, NUM_CLASSES)
    # feature mean, std
    body = feat_mean.astype("<f4").tobytes() + feat_std.astype("<f4").tobytes()
    # W1, b1, W2, b2
    body += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    body += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* feat-statmlp inference: ./infer weights.bin in.rec N
 * Computes 10 statistical features per 64-byte window, normalizes, runs tiny MLP (16 ReLU). */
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
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x46454154 || hd[1] != 1) { fprintf(stderr, "bad weights\n"); return 3; }
    int num_feats = hd[2], H = hd[3], C = hd[4];
    if (num_feats != 10 || H != 16 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    // expected size: header 20 + feat_mean[10]*4 + feat_std[10]*4 + W1[10*16]*4 + b1[16]*4 + W2[16*2]*4 + b2[2]*4
    long expected = 20 + 4L * (10 + 10 + 10*16 + 16 + 16*2 + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *feat_mean = ptr; ptr += 10;
    const float *feat_std = ptr; ptr += 10;
    const float *W1 = ptr; ptr += 10 * 16;
    const float *b1 = ptr; ptr += 16;
    const float *W2 = ptr; ptr += 16 * 2;
    const float *b2 = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *features = malloc(sizeof(float) * 10);
    float *hidden = malloc(sizeof(float) * 16);
    float *logits = malloc(sizeof(float) * 2);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute features
        float sum = 0.0f, sum2 = 0.0f;
        float maxv = -1e9, minv = 1e9;
        for (int j = 0; j < 64; j++) {
            float v = xi[j];
            sum += v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        float mean = sum / 64.0f;
        for (int j = 0; j < 64; j++) {
            float d = xi[j] - mean;
            sum2 += d * d;
        }
        float std = sqrtf(sum2 / 64.0f);
        if (std == 0.0f) std = 1.0f;

        // differences
        float max_diff = -1e9, min_diff = 1e9, mean_abs_diff = 0.0f;
        float diff[63];
        for (int j = 0; j < 63; j++) {
            float d = xi[j+1] - xi[j];
            diff[j] = d;
            if (d > max_diff) max_diff = d;
            if (d < min_diff) min_diff = d;
            mean_abs_diff += fabsf(d);
        }
        mean_abs_diff /= 63.0f;

        // lag-1 autocorrelation
        float sum_x1 = 0.0f, sum_x0 = 0.0f, sum_x1sq = 0.0f, sum_x0sq = 0.0f, sum_x1x0 = 0.0f;
        for (int j = 0; j < 63; j++) {
            float x1 = xi[j+1];
            float x0 = xi[j];
            sum_x1 += x1;
            sum_x0 += x0;
            sum_x1sq += x1 * x1;
            sum_x0sq += x0 * x0;
            sum_x1x0 += x1 * x0;
        }
        float mean_x1 = sum_x1 / 63.0f;
        float mean_x0 = sum_x0 / 63.0f;
        float var_x1 = sum_x1sq / 63.0f - mean_x1 * mean_x1;
        float var_x0 = sum_x0sq / 63.0f - mean_x0 * mean_x0;
        float cov = sum_x1x0 / 63.0f - mean_x1 * mean_x0;
        float autocorr = cov / (sqrtf(var_x1 * var_x0) + 1e-8f);

        // spike proportions
        float thresh_high = mean + 2.0f * std;
        float thresh_low = mean - 2.0f * std;
        int cnt_high = 0, cnt_low = 0;
        for (int j = 0; j < 64; j++) {
            if (xi[j] > thresh_high) cnt_high++;
            if (xi[j] < thresh_low) cnt_low++;
        }
        float prop_high = cnt_high / 64.0f;
        float prop_low = cnt_low / 64.0f;

        // zero-crossings of diff
        int zc = 0;
        for (int j = 1; j < 63; j++) {
            if (diff[j] * diff[j-1] < 0) zc++;
        }
        float zc_rate = zc / 62.0f;

        // pack features
        features[0] = mean;
        features[1] = std;
        features[2] = maxv;
        features[3] = minv;
        features[4] = max_diff;
        features[5] = min_diff;
        features[6] = mean_abs_diff;
        features[7] = autocorr;
        features[8] = prop_high;
        features[9] = prop_low;

        // normalize
        for (int f = 0; f < 10; f++) {
            features[f] = (features[f] - feat_mean[f]) / feat_std[f];
        }

        // MLP forward: hidden = ReLU(features @ W1 + b1)
        for (int h = 0; h < 16; h++) {
            float acc = b1[h];
            for (int f = 0; f < 10; f++) {
                acc += features[f] * W1[f * 16 + h];
            }
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }
        // output logits = hidden @ W2 + b2
        for (int c = 0; c < 2; c++) {
            float acc = b2[c];
            for (int h = 0; h < 16; h++) {
                acc += hidden[h] * W2[h * 2 + c];
            }
            logits[c] = acc;
        }
        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```