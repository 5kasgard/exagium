```hypothesis
Family: tsfeat (time-series handcrafted features + small MLP). The 64-sample windows are quantized sinusoids with three anomaly types (spike, level shift, frequency change). A linear model on raw bytes cannot easily capture frequency changes or distinguish spikes from noise. Extracting 20 statistical/spectral/temporal features (mean, std, half-window stats, autocorrelations, zero-crossings, differences, trend, energy ratio) gives a compact representation where anomalies are linearly more separable. A 20→32→2 MLP on normalized features should exceed label-linear's 0.9695 accuracy at very low inference cost (~5k instructions/item). Failure mode: if features are insufficiently discriminative or MLP overfits the small training set, accuracy will not beat 0.97.
```
```python
"""tsfeat: handcrafted time-series features + 1-hidden-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  magic(0x54534654), n_feat, H, C,
  feat_mean[n_feat], feat_std[n_feat],
  W1[n_feat*H], b1[H], W2[H*C], b2[C]  (all float32)"""
import json, math, struct, sys

import numpy as np

H = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100
N_FEAT = 20


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(x):  # x: (64,) uint8 -> (20,) float32
    x = x.astype(np.float32)
    f = np.empty(N_FEAT, np.float32)
    mean = x.mean()
    std = x.std() + 1e-8
    x_demean = x - mean
    # 1-4
    f[0] = mean
    f[1] = std
    f[2] = x.min()
    f[3] = x.max()
    # 5-8 half-window stats
    f[4] = x[:32].mean()
    f[5] = x[32:].mean()
    f[6] = x[:32].std() + 1e-8
    f[7] = x[32:].std() + 1e-8
    # 9 max abs deviation from mean
    f[8] = np.abs(x_demean).max()
    # 10 count > 3 std
    f[9] = float(np.sum(np.abs(x_demean) > 3 * std))
    # 11-14 autocorrelations at lags 1,2,4,8
    var = np.dot(x_demean, x_demean)
    for idx, lag in enumerate((1, 2, 4, 8)):
        f[10 + idx] = np.dot(x_demean[:-lag], x_demean[lag:]) / var if var > 0 else 0.0
    # 15 zero crossings of demeaned signal
    signs = np.sign(x_demean)
    f[14] = float(np.sum(signs[:-1] * signs[1:] < 0))
    # 16 mean abs first diff
    diff1 = np.abs(x[1:] - x[:-1])
    f[15] = diff1.mean()
    # 17 max abs first diff
    f[16] = diff1.max()
    # 18 mean abs second diff
    diff2 = np.abs(x[2:] - 2 * x[1:-1] + x[:-2])
    f[17] = diff2.mean() if len(diff2) > 0 else 0.0
    # 19 trend slope (linear regression on t=0..63)
    t = np.arange(64, dtype=np.float32)
    t_mean = 31.5
    t_var = 341.25  # var(t) = (64^2-1)/12
    f[18] = (np.dot(t, x) - 64 * t_mean * mean) / t_var
    # 20 energy ratio first_half / second_half
    e1 = np.dot(x[:32], x[:32])
    e2 = np.dot(x[32:], x[32:])
    f[19] = e1 / (e2 + 1e-8)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Extract features for all samples
    X = np.stack([extract_features(X_bytes[i]) for i in range(n)]).astype(np.float32)

    # Normalize features on training set
    feat_mean = X.mean(axis=0)
    feat_std = X.std(axis=0) + 1e-8
    X = (X - feat_mean) / feat_std

    C = 2
    rng = np.random.default_rng(SEED)
    k = N_FEAT
    # He init for ReLU
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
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
            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)  # dL/dlogits
            # backprop
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = g @ W2.T
            gh[a <= 0] = 0  # ReLU mask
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

    # Pack weights
    magic = 0x54534654  # 'TSFT'
    out = struct.pack("<4i", magic, N_FEAT, H, C)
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
/* tsfeat infer: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1). */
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

static void compute_features(const unsigned char *x, float *feat,
                             const float *feat_mean, const float *feat_std) {
    /* x: 64 uint8 -> 20 normalized features */
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];

    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += xf[i];
    mean /= 64.0f;

    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = xf[i] - mean;
        var += d * d;
    }
    float std = sqrtf(var / 64.0f) + 1e-8f;

    float x_demean[64];
    for (int i = 0; i < 64; i++) x_demean[i] = xf[i] - mean;

    float f_raw[20];
    f_raw[0] = mean;
    f_raw[1] = std;
    f_raw[2] = xf[0]; for (int i = 1; i < 64; i++) if (xf[i] < f_raw[2]) f_raw[2] = xf[i];
    f_raw[3] = xf[0]; for (int i = 1; i < 64; i++) if (xf[i] > f_raw[3]) f_raw[3] = xf[i];

    float mean1 = 0.0f, mean2 = 0.0f;
    for (int i = 0; i < 32; i++) mean1 += xf[i];
    for (int i = 32; i < 64; i++) mean2 += xf[i];
    f_raw[4] = mean1 / 32.0f;
    f_raw[5] = mean2 / 32.0f;

    float var1 = 0.0f, var2 = 0.0f;
    for (int i = 0; i < 32; i++) { float d = xf[i] - f_raw[4]; var1 += d * d; }
    for (int i = 32; i < 64; i++) { float d = xf[i] - f_raw[5]; var2 += d * d; }
    f_raw[6] = sqrtf(var1 / 32.0f) + 1e-8f;
    f_raw[7] = sqrtf(var2 / 32.0f) + 1e-8f;

    float max_abs_dev = 0.0f;
    for (int i = 0; i < 64; i++) {
        float ad = fabsf(x_demean[i]);
        if (ad > max_abs_dev) max_abs_dev = ad;
    }
    f_raw[8] = max_abs_dev;

    int cnt_3std = 0;
    for (int i = 0; i < 64; i++) if (fabsf(x_demean[i]) > 3.0f * std) cnt_3std++;
    f_raw[9] = (float)cnt_3std;

    float var_all = 0.0f;
    for (int i = 0; i < 64; i++) var_all += x_demean[i] * x_demean[i];
    int lags[4] = {1, 2, 4, 8};
    for (int li = 0; li < 4; li++) {
        int lag = lags[li];
        float ac = 0.0f;
        for (int i = 0; i < 64 - lag; i++) ac += x_demean[i] * x_demean[i + lag];
        f_raw[10 + li] = (var_all > 0) ? ac / var_all : 0.0f;
    }

    int zc = 0;
    for (int i = 0; i < 63; i++) if (x_demean[i] * x_demean[i + 1] < 0) zc++;
    f_raw[14] = (float)zc;

    float sum_abs_diff1 = 0.0f, max_abs_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = fabsf(xf[i + 1] - xf[i]);
        sum_abs_diff1 += d;
        if (d > max_abs_diff1) max_abs_diff1 = d;
    }
    f_raw[15] = sum_abs_diff1 / 63.0f;
    f_raw[16] = max_abs_diff1;

    float sum_abs_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d = fabsf(xf[i + 2] - 2.0f * xf[i + 1] + xf[i]);
        sum_abs_diff2 += d;
    }
    f_raw[17] = (62 > 0) ? sum_abs_diff2 / 62.0f : 0.0f;

    /* trend slope: sum(t*x) - 64*31.5*mean / 341.25 */
    float sum_tx = 0.0f;
    for (int i = 0; i < 64; i++) sum_tx += (float)i * xf[i];
    f_raw[18] = (sum_tx - 64.0f * 31.5f * mean) / 341.25f;

    float e1 = 0.0f, e2 = 0.0f;
    for (int i = 0; i < 32; i++) e1 += xf[i] * xf[i];
    for (int i = 32; i < 64; i++) e2 += xf[i] * xf[i];
    f_raw[19] = e1 / (e2 + 1e-8f);

    /* normalize */
    for (int i = 0; i < 20; i++) feat[i] = (f_raw[i] - feat_mean[i]) / feat_std[i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x54534654) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], H = hd[2], C = hd[3];
    if (n_feat != 20 || C != 2 || H != 32) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + (long)n_feat * 4 * 2 + (long)n_feat * H * 4 + H * 4 + (long)H * C * 4 + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std = feat_mean + n_feat;
    const float *W1 = feat_std + n_feat;
    const float *b1 = W1 + (long)n_feat * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * n_feat);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat, feat_mean, feat_std);

        /* hidden = ReLU(feat @ W1 + b1) */
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int f = 0; f < n_feat; f++) sum += feat[f] * W1[(long)f * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        /* logits = hidden @ W2 + b2 */
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```