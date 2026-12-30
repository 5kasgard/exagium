```hypothesis
Family: feat-stat (15 statistical time-series features + 15→16→2 MLP). Anomalies (spike, level shift, frequency change) in 64-sample quantized sinusoids produce distinct signatures in moments, differences, autocorrelations, and zero-crossings. A fixed feature set captures these with 15× fewer parameters than per-byte tables, enabling a tiny MLP that should exceed label-linear accuracy at lower inference cost. Failure: dev accuracy ≤ label-linear baseline or Python/C feature mismatch causes infer errors.
```
```python
"""feat-stat: statistical time-series features + tiny MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Features (15): mean, std, min, max, mean|diff1|, std(diff1), max|diff1|, autocorr@1,2,4,8,16, zero_cross, mean|diff2|, sum(diff2^2).
MLP: 15->16(ReLU)->2. Adam lr=3e-3 L2=1e-4 batch=64 epochs=min(100,ceil(600000/n)). Seed=1.
Weights: magic 0x5453464D, n_feat, H, C, feat_mean[15], feat_std[15], W1[15*16], b1[16], W2[16*2], b2[2] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):  # X: (n, 64) uint8
    n, d = X.shape
    Xf = X.astype(np.float32)
    feats = np.zeros((n, 15), np.float32)

    # 0: mean
    mu = Xf.mean(axis=1)
    feats[:, 0] = mu
    # 1: std
    feats[:, 1] = Xf.std(axis=1)
    # 2: min
    feats[:, 2] = Xf.min(axis=1)
    # 3: max
    feats[:, 3] = Xf.max(axis=1)
    # 4: mean_abs_diff1
    diff1 = np.abs(Xf[:, 1:] - Xf[:, :-1])
    feats[:, 4] = diff1.mean(axis=1)
    # 5: std_diff1
    diff1_raw = Xf[:, 1:] - Xf[:, :-1]
    feats[:, 5] = diff1_raw.std(axis=1)
    # 6: max_abs_diff1
    feats[:, 6] = diff1.max(axis=1)
    # 7-11: autocorr at lags 1,2,4,8,16
    Xc = Xf - mu[:, None]
    var = (Xc * Xc).sum(axis=1)
    lags = [1, 2, 4, 8, 16]
    for idx, lag in enumerate(lags):
        if lag < d:
            num = (Xc[:, :-lag] * Xc[:, lag:]).sum(axis=1)
            feats[:, 7 + idx] = num / (var + 1e-8)
        else:
            feats[:, 7 + idx] = 0.0
    # 12: zero_crossings
    signs = np.sign(Xc)
    zc = ((signs[:, 1:] * signs[:, :-1]) < 0).sum(axis=1)
    feats[:, 12] = zc.astype(np.float32)
    # 13: mean_abs_diff2
    diff2 = np.abs(Xf[:, 2:] - 2 * Xf[:, 1:-1] + Xf[:, :-2])
    feats[:, 13] = diff2.mean(axis=1)
    # 14: energy_high (sum of squared 2nd diff)
    diff2_raw = Xf[:, 2:] - 2 * Xf[:, 1:-1] + Xf[:, :-2]
    feats[:, 14] = (diff2_raw * diff2_raw).sum(axis=1)

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    d = card["input"]["bytes"]
    assert d == 64

    Z = extract_features(X)  # (n, 15)
    n, k = Z.shape
    assert k == 15

    rng = np.random.default_rng(SEED)
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (Z - feat_mean) / feat_std
    Z = Z.astype(np.float32)

    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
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
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            gh = g @ W2.T
            gh[a <= 0] = 0
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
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

    out = struct.pack("<4i", 0x5453464D, 15, H, C)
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
/* feat-stat: statistical features + tiny MLP for anomaly detection.
 * ./infer weights.bin in.rec N
 * Weights: magic 0x5453464D, n_feat=15, H=16, C=2, feat_mean[15], feat_std[15], W1[15*16], b1[16], W2[16*2], b2[2] */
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

static void compute_features(const unsigned char *x, float *feat) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];

    float sum = 0.0f;
    for (int i = 0; i < 64; i++) sum += xf[i];
    float mean = sum / 64.0f;
    feat[0] = mean;

    float var_sum = 0.0f;
    float min_v = xf[0], max_v = xf[0];
    for (int i = 0; i < 64; i++) {
        float d = xf[i] - mean;
        var_sum += d * d;
        if (xf[i] < min_v) min_v = xf[i];
        if (xf[i] > max_v) max_v = xf[i];
    }
    feat[1] = sqrtf(var_sum / 64.0f);
    feat[2] = min_v;
    feat[3] = max_v;

    float diff1_sum = 0.0f, diff1_abs_sum = 0.0f, diff1_sq_sum = 0.0f;
    float max_abs_diff1 = 0.0f;
    for (int i = 1; i < 64; i++) {
        float d = xf[i] - xf[i-1];
        float ad = fabsf(d);
        diff1_sum += d;
        diff1_abs_sum += ad;
        diff1_sq_sum += d * d;
        if (ad > max_abs_diff1) max_abs_diff1 = ad;
    }
    float mean_diff1 = diff1_sum / 63.0f;
    feat[4] = diff1_abs_sum / 63.0f;
    feat[5] = sqrtf(diff1_sq_sum / 63.0f - mean_diff1 * mean_diff1);
    feat[6] = max_abs_diff1;

    int lags[5] = {1, 2, 4, 8, 16};
    for (int li = 0; li < 5; li++) {
        int lag = lags[li];
        float num = 0.0f;
        for (int i = 0; i < 64 - lag; i++) {
            num += (xf[i] - mean) * (xf[i + lag] - mean);
        }
        feat[7 + li] = (var_sum > 1e-8f) ? num / var_sum : 0.0f;
    }

    int zc = 0;
    float prev_sign = (xf[0] - mean >= 0) ? 1.0f : -1.0f;
    for (int i = 1; i < 64; i++) {
        float curr_sign = (xf[i] - mean >= 0) ? 1.0f : -1.0f;
        if (prev_sign * curr_sign < 0) zc++;
        prev_sign = curr_sign;
    }
    feat[12] = (float)zc;

    float diff2_abs_sum = 0.0f;
    float diff2_sq_sum = 0.0f;
    for (int i = 2; i < 64; i++) {
        float d2 = xf[i] - 2.0f * xf[i-1] + xf[i-2];
        diff2_abs_sum += fabsf(d2);
        diff2_sq_sum += d2 * d2;
    }
    feat[13] = diff2_abs_sum / 62.0f;
    feat[14] = diff2_sq_sum;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x5453464D) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_feat = hd[1], H = hd[2], C = hd[3];
    if (n_feat != 15 || H != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 16 + 4L * (15 + 15 + 15*16 + 16 + 16*2 + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std = feat_mean + 15;
    const float *W1 = feat_std + 15;
    const float *b1 = W1 + 15*16;
    const float *W2 = b1 + 16;
    const float *b2 = W2 + 16*2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[15];
    float hidden[16];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        compute_features(xi, feat);

        for (int j = 0; j < 15; j++) {
            feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        }

        for (int h = 0; h < 16; h++) {
            float sum = b1[h];
            for (int j = 0; j < 15; j++) {
                sum += feat[j] * W1[j * 16 + h];
            }
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        for (int c = 0; c < 2; c++) {
            float sum = b2[c];
            for (int h = 0; h < 16; h++) {
                sum += hidden[h] * W2[h * 2 + c];
            }
            logits[c] = sum;
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```