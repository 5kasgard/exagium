```hypothesis
Family: label-tfeat (temporal features + small MLP). The anomaly windows are 64-sample quantized sinusoids; anomalies (spikes, level shifts, frequency changes) break the periodic structure in ways that per-position linear models miss. Handcrafted temporal features (autocorrelation lags 1–8, differences, moments, zero-crossings, half-window statistics) capture these breaks. A 20-feature → 16-ReLU → 2-class MLP should beat label-linear on dev accuracy at similar CPU cost (feature extraction is O(64), MLP is 20×16+16×2 MACs). Failure: if dev accuracy ≤ label-linear, or if feature extraction dominates latency.
```

```python
"""label-tfeat: temporal features + small MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
HIDDEN_CANDIDATES = [8, 16, 32]  # tuned on last 20% of train.in


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8 -> (n, 20) float64
    n = X.shape[0]
    feats = np.zeros((n, 20), np.float64)
    x = X.astype(np.float64)
    xc = x - x.mean(axis=1, keepdims=True)
    var = xc.var(axis=1)
    std = np.sqrt(var + 1e-12)

    feats[:, 0] = x.mean(axis=1)
    feats[:, 1] = std
    feats[:, 2] = x.max(axis=1) - x.min(axis=1)

    diff1 = np.diff(x, axis=1)
    feats[:, 3] = np.abs(diff1).mean(axis=1)
    diff2 = np.diff(diff1, axis=1)
    feats[:, 4] = np.abs(diff2).mean(axis=1)

    for lag in range(1, 9):
        if lag < 64:
            num = (xc[:, :-lag] * xc[:, lag:]).sum(axis=1) / (64 - lag)
            feats[:, 4 + lag] = num / (var + 1e-12)
        else:
            feats[:, 4 + lag] = 0.0

    zc = ((xc[:, :-1] * xc[:, 1:]) < 0).sum(axis=1)
    feats[:, 12] = zc / 63.0

    feats[:, 13] = ((xc / std[:, None]) ** 3).mean(axis=1)
    feats[:, 14] = ((xc / std[:, None]) ** 4).mean(axis=1) - 3.0

    feats[:, 15] = x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1)
    feats[:, 16] = np.abs(diff1).max(axis=1)

    feats[:, 17] = (x > (x.mean(axis=1, keepdims=True) + 3 * std[:, None])).sum(axis=1) / 64.0
    feats[:, 18] = (x < (x.mean(axis=1, keepdims=True) - 3 * std[:, None])).sum(axis=1) / 64.0

    # constant feature for bias (optional, but MLP has bias)
    feats[:, 19] = 1.0
    return feats


def train_mlp(Z, y, C, H, rng, epochs):
    n, k = Z.shape
    if H:
        W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
        b1 = np.zeros(H, np.float32)
        W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = np.zeros((k, C), np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            if H:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = softmax_grad(h @ W2 + b2, yy)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = softmax_grad(z @ W1 + b1, yy)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return params


def evaluate(Z, y, params, H, C):
    if H:
        W1, b1, W2, b2 = params
        a = Z @ W1 + b1
        h = np.maximum(a, 0)
        logits = h @ W2 + b2
    else:
        W1, b1 = params
        logits = Z @ W1 + b1
    pred = logits.argmax(axis=1)
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    # compute features
    F = compute_features(X)
    # normalize features (except last constant)
    feat_mean = F[:, :-1].mean(axis=0)
    feat_std = F[:, :-1].std(axis=0) + 1e-12
    F[:, :-1] = (F[:, :-1] - feat_mean) / feat_std
    F = F.astype(np.float32)

    n = F.shape[0]
    tune_start = int(0.8 * n)
    Z_tr, Z_tune = F[:tune_start], F[tune_start:]
    y_tr, y_tune = y[:tune_start], y[tune_start:]

    rng = np.random.default_rng(SEED)
    best_H, best_acc, best_params = 0, -1.0, None
    for H in HIDDEN_CANDIDATES:
        params = train_mlp(Z_tr, y_tr, C, H, rng,
                           min(MAX_EPOCHS, math.ceil(SAMPLES / len(Z_tr))))
        acc = evaluate(Z_tune, y_tune, params, H, C)
        if acc > best_acc:
            best_acc, best_H, best_params = acc, H, params

    # retrain on all data with best_H
    rng = np.random.default_rng(SEED)
    final_params = train_mlp(F, y, C, best_H, rng,
                             min(MAX_EPOCHS, math.ceil(SAMPLES / n)))

    # pack weights: magic, n_feat, H, C, feat_mean, feat_std, W1, b1, [W2, b2]
    k = F.shape[1]
    magic = 0x54464531  # 'TFE1'
    out = struct.pack("<4i", magic, k, best_H, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    for p in final_params:
        out += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-tfeat infer: ./infer weights.bin in.rec N
 * Computes 20 temporal features per 64-byte window, normalizes, runs MLP. */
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

static void compute_features(const unsigned char *x, float *feat, const float *fmean, const float *fstd) {
    /* x: 64 bytes, feat: 20 floats (output), fmean/fstd: 19 floats each */
    float xf[64];
    float sum = 0.0f, sum2 = 0.0f;
    float xmin = 255.0f, xmax = 0.0f;
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        xf[i] = v;
        sum += v;
        sum2 += v * v;
        if (v < xmin) xmin = v;
        if (v > xmax) xmax = v;
    }
    float mean = sum / 64.0f;
    float var = sum2 / 64.0f - mean * mean;
    if (var < 0) var = 0;
    float std = sqrtf(var + 1e-12f);

    feat[0] = mean;
    feat[1] = std;
    feat[2] = xmax - xmin;

    float diff1[63], abs_diff1_sum = 0.0f, max_abs_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = xf[i + 1] - xf[i];
        diff1[i] = d;
        float ad = fabsf(d);
        abs_diff1_sum += ad;
        if (ad > max_abs_diff1) max_abs_diff1 = ad;
    }
    feat[3] = abs_diff1_sum / 63.0f;

    float diff2[62], abs_diff2_sum = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d = diff1[i + 1] - diff1[i];
        diff2[i] = d;
        abs_diff2_sum += fabsf(d);
    }
    feat[4] = abs_diff2_sum / 62.0f;

    /* autocorr lags 1-8 */
    float xc[64];
    for (int i = 0; i < 64; i++) xc[i] = xf[i] - mean;
    for (int lag = 1; lag <= 8; lag++) {
        float num = 0.0f;
        for (int i = 0; i < 64 - lag; i++) num += xc[i] * xc[i + lag];
        num /= (64 - lag);
        feat[4 + lag] = (var > 1e-12f) ? num / var : 0.0f;
    }

    /* zero crossing rate */
    int zc = 0;
    for (int i = 0; i < 63; i++) if (xc[i] * xc[i + 1] < 0) zc++;
    feat[12] = (float)zc / 63.0f;

    /* skewness, kurtosis */
    if (var > 1e-12f) {
        float skew = 0.0f, kurt = 0.0f;
        float istd = 1.0f / std;
        for (int i = 0; i < 64; i++) {
            float z = xc[i] * istd;
            skew += z * z * z;
            kurt += z * z * z * z;
        }
        feat[13] = skew / 64.0f;
        feat[14] = kurt / 64.0f - 3.0f;
    } else {
        feat[13] = feat[14] = 0.0f;
    }

    /* half-window mean diff */
    float sum_first = 0.0f, sum_second = 0.0f;
    for (int i = 0; i < 32; i++) sum_first += xf[i];
    for (int i = 32; i < 64; i++) sum_second += xf[i];
    feat[15] = sum_first / 32.0f - sum_second / 32.0f;

    feat[16] = max_abs_diff1;

    /* outlier rates */
    float hi_thresh = mean + 3.0f * std;
    float lo_thresh = mean - 3.0f * std;
    int hi = 0, lo = 0;
    for (int i = 0; i < 64; i++) {
        if (xf[i] > hi_thresh) hi++;
        if (xf[i] < lo_thresh) lo++;
    }
    feat[17] = (float)hi / 64.0f;
    feat[18] = (float)lo / 64.0f;

    feat[19] = 1.0f;  /* bias feature */

    /* normalize first 19 features */
    for (int i = 0; i < 19; i++) {
        feat[i] = (feat[i] - fmean[i]) / fstd[i];
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x54464531) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int k = hd[1], H = hd[2], C = hd[3];
    if (k != 20 || C != 2 || H < 0 || H > 128) { fprintf(stderr, "bad weights dims\n"); return 3; }

    size_t expected = 16 + 4L * (19 + 19 + (long)k * H + H + (H ? (long)H * C + C : 0));
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    float *fmean = (float *)(hd + 4);
    float *fstd = fmean + 19;
    float *W1 = fstd + 19;
    float *b1 = W1 + (long)k * H;
    float *W2 = b1 + H;
    float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[20];
    float *hidden = H ? malloc(sizeof(float) * H) : NULL;
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if (len != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, len); return 3; }
        compute_features(xi, feat, fmean, fstd);

        if (H) {
            for (int h = 0; h < H; h++) {
                float acc = b1[h];
                for (int j = 0; j < k; j++) acc += feat[j] * W1[(long)j * H + h];
                hidden[h] = acc > 0.0f ? acc : 0.0f;
            }
            for (int c = 0; c < C; c++) {
                float acc = b2[c];
                for (int h = 0; h < H; h++) acc += hidden[h] * W2[(long)h * C + c];
                scores[c] = acc;
            }
        } else {
            for (int c = 0; c < C; c++) {
                float acc = b1[c];
                for (int j = 0; j < k; j++) acc += feat[j] * W1[(long)j * C + c];
                scores[c] = acc;
            }
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```