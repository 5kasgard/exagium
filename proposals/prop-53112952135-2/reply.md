```hypothesis
Family: anomfeat-mlp. Computes 16 handcrafted time-series features per 64-byte window (moments, differences, autocorrelations, half-window contrasts) and classifies with a 1-hidden-layer ReLU MLP (16 units). The anomalies (spike, level shift, frequency change) directly affect these features, so a small MLP should separate classes well. If dev accuracy ≤ 0.988 or inference cost > 10k instructions/item, the feature set is insufficient or the model too small.
```

```python
"""anomfeat-mlp: feature-based MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features: 16 handcrafted stats from 64-byte window.
MLP: 16 hidden ReLU units, 2 output classes. Adam lr=3e-3, L2=1e-4, batch=64.
Weights format: magic 0x414E4F4D, n_feat, H, C; float32 mean[16], std[16], W1[16*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 16
MAGIC = 0x414E4F4D  # "MONA" in little-endian

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(buf):
    """buf: bytes length 64 -> float32[16]"""
    arr = np.frombuffer(buf, dtype=np.uint8).astype(np.float32)
    # basic stats
    mean = arr.mean()
    std = arr.std()
    minv = arr.min()
    maxv = arr.max()
    # first differences
    diff1 = arr[1:] - arr[:-1]
    mean_diff1 = diff1.mean()
    std_diff1 = diff1.std()
    max_abs_diff1 = np.abs(diff1).max()
    # second differences
    diff2 = diff1[1:] - diff1[:-1]
    mean_diff2 = diff2.mean()
    std_diff2 = diff2.std()
    max_abs_diff2 = np.abs(diff2).max()
    # autocorrelation lag 1, 2
    def autocorr(lag):
        x = arr[:-lag]
        y = arr[lag:]
        xm = x.mean()
        ym = y.mean()
        xc = x - xm
        yc = y - ym
        num = np.sum(xc * yc)
        den = np.sqrt(np.sum(xc*xc) * np.sum(yc*yc))
        return num / den if den != 0 else 0.0
    ac1 = autocorr(1)
    ac2 = autocorr(2)
    # zero crossings of centered signal
    centered = arr - mean
    zero_cross = np.sum((centered[:-1] * centered[1:]) < 0).astype(np.float32)
    # half-window contrasts
    half = 32
    first = arr[:half]
    second = arr[half:]
    mean_diff_half = first.mean() - second.mean()
    std_diff_half = first.std() - second.std()
    def autocorr_half(seg):
        if len(seg) <= 1:
            return 0.0
        x = seg[:-1]
        y = seg[1:]
        xm = x.mean()
        ym = y.mean()
        xc = x - xm
        yc = y - ym
        num = np.sum(xc * yc)
        den = np.sqrt(np.sum(xc*xc) * np.sum(yc*yc))
        return num / den if den != 0 else 0.0
    ac1_first = autocorr_half(first)
    ac1_second = autocorr_half(second)
    ac1_diff_half = ac1_first - ac1_second

    feats = np.array([mean, std, minv, maxv,
                      mean_diff1, std_diff1, max_abs_diff1,
                      mean_diff2, std_diff2, max_abs_diff2,
                      ac1, ac2,
                      zero_cross,
                      mean_diff_half, std_diff_half,
                      ac1_diff_half], dtype=np.float32)
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    X_raw = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(X_raw)
    # compute features
    X = np.zeros((n, N_FEAT), dtype=np.float32)
    for i, buf in enumerate(X_raw):
        X[i] = compute_features(buf)
    # normalize
    feat_mean = X.mean(axis=0)
    feat_std = X.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    X = (X - feat_mean) / feat_std
    C = card["classes"]
    rng = np.random.default_rng(SEED)
    # init weights
    W1 = (rng.uniform(-1, 1, (N_FEAT, H)) * math.sqrt(6.0 / N_FEAT)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # softmax gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = g @ W2.T
            gh[a <= 0] = 0.0  # ReLU mask
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(0)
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
    # pack weights
    out = struct.pack("<4i", MAGIC, N_FEAT, H, C)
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
/* anomfeat-mlp inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte class (0/1). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define N_FEAT 16
#define MAGIC 0x414E4F4D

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

static void compute_features(const unsigned char *buf, float *feat) {
    float arr[64];
    for (int i = 0; i < 64; i++) arr[i] = (float)buf[i];
    // basic stats
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += arr[i];
    mean /= 64.0f;
    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = arr[i] - mean; var += d * d; }
    float std = sqrtf(var / 64.0f);
    float minv = arr[0], maxv = arr[0];
    for (int i = 1; i < 64; i++) { if (arr[i] < minv) minv = arr[i]; if (arr[i] > maxv) maxv = arr[i]; }
    // first differences
    float diff1[63];
    float mean_diff1 = 0.0f, var_diff1 = 0.0f, max_abs_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        diff1[i] = arr[i+1] - arr[i];
        mean_diff1 += diff1[i];
    }
    mean_diff1 /= 63.0f;
    for (int i = 0; i < 63; i++) {
        float d = diff1[i] - mean_diff1;
        var_diff1 += d * d;
        float ad = diff1[i] >= 0 ? diff1[i] : -diff1[i];
        if (ad > max_abs_diff1) max_abs_diff1 = ad;
    }
    float std_diff1 = sqrtf(var_diff1 / 63.0f);
    // second differences
    float diff2[62];
    float mean_diff2 = 0.0f, var_diff2 = 0.0f, max_abs_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        diff2[i] = diff1[i+1] - diff1[i];
        mean_diff2 += diff2[i];
    }
    mean_diff2 /= 62.0f;
    for (int i = 0; i < 62; i++) {
        float d = diff2[i] - mean_diff2;
        var_diff2 += d * d;
        float ad = diff2[i] >= 0 ? diff2[i] : -diff2[i];
        if (ad > max_abs_diff2) max_abs_diff2 = ad;
    }
    float std_diff2 = sqrtf(var_diff2 / 62.0f);
    // autocorrelation lag 1, 2
    auto autocorr = [&](int lag) -> float {
        float xm = 0.0f, ym = 0.0f;
        for (int i = 0; i < 64 - lag; i++) { xm += arr[i]; ym += arr[i+lag]; }
        xm /= (64 - lag); ym /= (64 - lag);
        float num = 0.0f, dx2 = 0.0f, dy2 = 0.0f;
        for (int i = 0; i < 64 - lag; i++) {
            float dx = arr[i] - xm;
            float dy = arr[i+lag] - ym;
            num += dx * dy;
            dx2 += dx * dx;
            dy2 += dy * dy;
        }
        float den = sqrtf(dx2 * dy2);
        return den != 0.0f ? num / den : 0.0f;
    };
    float ac1 = autocorr(1);
    float ac2 = autocorr(2);
    // zero crossings of centered signal
    int zero_cross = 0;
    for (int i = 0; i < 63; i++) {
        float c1 = arr[i] - mean;
        float c2 = arr[i+1] - mean;
        if (c1 * c2 < 0.0f) zero_cross++;
    }
    // half-window contrasts
    int half = 32;
    float first[32], second[32];
    for (int i = 0; i < 32; i++) { first[i] = arr[i]; second[i] = arr[i+32]; }
    float mean_first = 0.0f, mean_second = 0.0f;
    for (int i = 0; i < 32; i++) { mean_first += first[i]; mean_second += second[i]; }
    mean_first /= 32.0f; mean_second /= 32.0f;
    float var_first = 0.0f, var_second = 0.0f;
    for (int i = 0; i < 32; i++) {
        float d1 = first[i] - mean_first;
        float d2 = second[i] - mean_second;
        var_first += d1 * d1;
        var_second += d2 * d2;
    }
    float std_first = sqrtf(var_first / 32.0f);
    float std_second = sqrtf(var_second / 32.0f);
    float mean_diff_half = mean_first - mean_second;
    float std_diff_half = std_first - std_second;
    // autocorr lag 1 for each half
    auto autocorr_half = [&](float *seg) -> float {
        float xm = 0.0f, ym = 0.0f;
        for (int i = 0; i < 31; i++) { xm += seg[i]; ym += seg[i+1]; }
        xm /= 31.0f; ym /= 31.0f;
        float num = 0.0f, dx2 = 0.0f, dy2 = 0.0f;
        for (int i = 0; i < 31; i++) {
            float dx = seg[i] - xm;
            float dy = seg[i+1] - ym;
            num += dx * dy;
            dx2 += dx * dx;
            dy2 += dy * dy;
        }
        float den = sqrtf(dx2 * dy2);
        return den != 0.0f ? num / den : 0.0f;
    };
    float ac1_first = autocorr_half(first);
    float ac1_second = autocorr_half(second);
    float ac1_diff_half = ac1_first - ac1_second;

    feat[0] = mean; feat[1] = std; feat[2] = minv; feat[3] = maxv;
    feat[4] = mean_diff1; feat[5] = std_diff1; feat[6] = max_abs_diff1;
    feat[7] = mean_diff2; feat[8] = std_diff2; feat[9] = max_abs_diff2;
    feat[10] = ac1; feat[11] = ac2;
    feat[12] = (float)zero_cross;
    feat[13] = mean_diff_half; feat[14] = std_diff_half;
    feat[15] = ac1_diff_half;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != MAGIC) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], H = hd[2], C = hd[3];
    if (n_feat != N_FEAT || C != 2 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (2 * N_FEAT + N_FEAT * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std = feat_mean + N_FEAT;
    const float *W1 = feat_std + N_FEAT;
    const float *b1 = W1 + N_FEAT * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[N_FEAT], hidden[H], scores[C];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        // normalize
        for (int j = 0; j < N_FEAT; j++) feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        // hidden layer
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < N_FEAT; j++) sum += feat[j] * W1[j * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
            scores[c] = sum;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```