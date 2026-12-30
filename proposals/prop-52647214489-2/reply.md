```hypothesis
Family: anofeat-linear (handcrafted features + logistic regression).
Why: The anomaly types (spikes, level shifts, frequency changes) in noisy sinusoids produce distinct signatures in statistical features (moments, differences, autocorrelation, zero-crossings) that a linear classifier can separate well. 10 features capture these cheaply.
Failure: If dev accuracy < 0.975 (below featlog's 0.9795) or instructions/item > 10000 (above featlog's 4433), the feature set is insufficient or too costly.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X_bytes):
    n = X_bytes.shape[0]
    X = X_bytes.astype(np.float32)
    feats = np.zeros((n, F), dtype=np.float32)

    feats[:, 0] = X.mean(axis=1)
    feats[:, 1] = X.std(axis=1)
    feats[:, 2] = X.max(axis=1) - X.min(axis=1)

    diff1 = np.diff(X, axis=1)
    abs_diff1 = np.abs(diff1)
    feats[:, 3] = abs_diff1.mean(axis=1)
    feats[:, 4] = abs_diff1.max(axis=1)

    diff2 = np.diff(diff1, axis=1)
    abs_diff2 = np.abs(diff2)
    feats[:, 5] = abs_diff2.mean(axis=1)
    feats[:, 9] = np.sum(diff2 * diff2, axis=1)

    centered = X - X.mean(axis=1, keepdims=True)
    signs = np.sign(centered)
    zero_cross = np.sum((signs[:, :-1] * signs[:, 1:]) < 0, axis=1)
    feats[:, 6] = zero_cross.astype(np.float32)

    xc = centered
    num1 = np.sum(xc[:, :-1] * xc[:, 1:], axis=1)
    num2 = np.sum(xc[:, :-2] * xc[:, 2:], axis=1)
    den = np.sum(xc * xc, axis=1) + 1e-8
    feats[:, 7] = num1 / den
    feats[:, 8] = num2 / den

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    Z = extract_features(X_bytes)
    n, F_actual = Z.shape
    assert F_actual == F

    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0) + 1e-8
    Z_norm = (Z - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, y_true):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_true)), y_true] -= 1.0
        return (probs / len(y_true)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_norm[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    magic = 0x414E4F46
    out = struct.pack("<3i", magic, F, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (C != 2 || F != 10) { fprintf(stderr, "bad model dims\n"); return 3; }
    if (nw != 12 + 4*F + 4*F + 4*F*C + 4*C) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(hd + 3);
    const float *feat_std = feat_mean + F;
    const float *W = feat_std + F;
    const float *b = W + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float features[10];
    float normalized[10];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xf[j];
        features[0] = sum / 64.0f;

        float mean = features[0];
        float var_sum = 0.0f;
        float min_val = xf[0], max_val = xf[0];
        for (int j = 0; j < 64; j++) {
            float d = xf[j] - mean;
            var_sum += d * d;
            if (xf[j] < min_val) min_val = xf[j];
            if (xf[j] > max_val) max_val = xf[j];
        }
        features[1] = sqrtf(var_sum / 64.0f);
        features[2] = max_val - min_val;

        float diff1[63];
        float abs_diff1_sum = 0.0f;
        float abs_diff1_max = 0.0f;
        for (int j = 0; j < 63; j++) {
            float d = xf[j+1] - xf[j];
            diff1[j] = d;
            float ad = fabsf(d);
            abs_diff1_sum += ad;
            if (ad > abs_diff1_max) abs_diff1_max = ad;
        }
        features[3] = abs_diff1_sum / 63.0f;
        features[4] = abs_diff1_max;

        float diff2[62];
        float abs_diff2_sum = 0.0f;
        float diff2_sq_sum = 0.0f;
        for (int j = 0; j < 62; j++) {
            float d = diff1[j+1] - diff1[j];
            diff2[j] = d;
            abs_diff2_sum += fabsf(d);
            diff2_sq_sum += d * d;
        }
        features[5] = abs_diff2_sum / 62.0f;
        features[9] = diff2_sq_sum;

        int zero_cross = 0;
        float prev_sign = (xf[0] > mean) ? 1.0f : ((xf[0] < mean) ? -1.0f : 0.0f);
        for (int j = 1; j < 64; j++) {
            float curr_sign = (xf[j] > mean) ? 1.0f : ((xf[j] < mean) ? -1.0f : 0.0f);
            if (prev_sign * curr_sign < 0) zero_cross++;
            if (curr_sign != 0) prev_sign = curr_sign;
        }
        features[6] = (float)zero_cross;

        float num1 = 0.0f, num2 = 0.0f, den = var_sum;
        for (int j = 0; j < 63; j++) num1 += (xf[j] - mean) * (xf[j+1] - mean);
        for (int j = 0; j < 62; j++) num2 += (xf[j] - mean) * (xf[j+2] - mean);
        features[7] = num1 / (den + 1e-8f);
        features[8] = num2 / (den + 1e-8f);

        for (int f = 0; f < F; f++) normalized[f] = (features[f] - feat_mean[f]) / feat_std[f];

        scores[0] = b[0]; scores[1] = b[1];
        for (int f = 0; f < F; f++) {
            scores[0] += normalized[f] * W[f * C + 0];
            scores[1] += normalized[f] * W[f * C + 1];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```