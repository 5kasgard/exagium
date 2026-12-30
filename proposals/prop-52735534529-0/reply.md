```hypothesis
Family: statmlp (statistical features + small MLP). The anomaly types (spike, level shift, frequency change) create distinct signatures in low-order statistics and difference moments of the 64-sample window. A fixed set of ~20 hand-crafted features (mean, std, min, max, diff stats, spike score, level-shift score, zero-crossing rates, autocorr) captures these efficiently. A 32-unit ReLU MLP on top separates classes with far fewer ops than a CNN. If dev accuracy ≤0.97 or instructions/item >10k, the approach fails to beat the front.
```
```python
"""statmlp: statistical features + 1-hidden-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports: magic 0x53544D4C, F, H, C; float32 feat_mean[F], feat_std[F];
         W1[H][F], b1[H], W2[C][H], b2[C] (all row-major)."""
import json, math, struct, sys

import numpy as np

F = 20          # number of features
H = 32          # hidden units
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def compute_features(X):  # X: (n, 64) uint8 -> (n, F) float32
    n = X.shape[0]
    x = X.astype(np.float32)
    feats = np.zeros((n, F), dtype=np.float32)

    # 0: mean, 1: std, 2: min, 3: max, 4: range
    feats[:, 0] = x.mean(axis=1)
    feats[:, 1] = x.std(axis=1)
    feats[:, 2] = x.min(axis=1)
    feats[:, 3] = x.max(axis=1)
    feats[:, 4] = feats[:, 3] - feats[:, 2]

    # first differences (63)
    d1 = x[:, 1:] - x[:, :-1]
    feats[:, 5] = np.abs(d1).mean(axis=1)          # mean abs diff
    feats[:, 6] = d1.std(axis=1)                   # std diff
    feats[:, 7] = d1.max(axis=1)                   # max diff
    feats[:, 8] = d1.min(axis=1)                   # min diff

    # second differences (62)
    d2 = d1[:, 1:] - d1[:, :-1]
    feats[:, 9] = np.abs(d2).mean(axis=1)          # mean abs 2nd diff
    feats[:, 10] = d2.std(axis=1)                  # std 2nd diff
    feats[:, 11] = np.abs(d2).max(axis=1)          # max abs 2nd diff

    # 12: spike score - max deviation from local median (window 5)
    spike = np.zeros(n, dtype=np.float32)
    for i in range(2, 62):
        local = x[:, i-2:i+3]
        med = np.median(local, axis=1)
        dev = np.abs(x[:, i] - med)
        spike = np.maximum(spike, dev)
    feats[:, 12] = spike

    # 13: level shift - |mean(first half) - mean(second half)|
    feats[:, 13] = np.abs(x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1))

    # 14: zero crossing rate (sign changes in d1)
    zc = ((d1[:, 1:] * d1[:, :-1]) < 0).sum(axis=1).astype(np.float32)
    feats[:, 14] = zc / 62.0

    # 15: zero crossing rate diff between halves
    zc1 = ((d1[:, :31, 1:] * d1[:, :31, :-1]) < 0).sum(axis=1).astype(np.float32)
    zc2 = ((d1[:, 31:, 1:] * d1[:, 31:, :-1]) < 0).sum(axis=1).astype(np.float32)
    feats[:, 15] = np.abs(zc1 / 30.0 - zc2 / 30.0)

    # 16: autocorr at lag 1 (normalized)
    xc = x - x.mean(axis=1, keepdims=True)
    ac1 = (xc[:, :-1] * xc[:, 1:]).sum(axis=1) / (xc * xc).sum(axis=1).clip(min=1e-6)
    feats[:, 16] = ac1

    # 17: autocorr diff between halves
    xc1 = x[:, :32] - x[:, :32].mean(axis=1, keepdims=True)
    xc2 = x[:, 32:] - x[:, 32:].mean(axis=1, keepdims=True)
    ac1_h1 = (xc1[:, :-1] * xc1[:, 1:]).sum(axis=1) / (xc1 * xc1).sum(axis=1).clip(min=1e-6)
    ac1_h2 = (xc2[:, :-1] * xc2[:, 1:]).sum(axis=1) / (xc2 * xc2).sum(axis=1).clip(min=1e-6)
    feats[:, 17] = np.abs(ac1_h1 - ac1_h2)

    # 18: spectral centroid approx via zero-crossing density weighted by amplitude
    feats[:, 18] = (zc * np.abs(d1).mean(axis=1)) / (x.std(axis=1).clip(min=1e-6) + 1e-6)

    # 19: kurtosis of first diff (spikes -> high kurtosis)
    d1_mean = d1.mean(axis=1, keepdims=True)
    d1_std = d1.std(axis=1, keepdims=True).clip(min=1e-6)
    d1_z = (d1 - d1_mean) / d1_std
    feats[:, 19] = (d1_z ** 4).mean(axis=1) - 3.0

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    Z = compute_features(X)  # (n, F)
    n, f = Z.shape
    assert f == F

    # Standardize features
    feat_mean = Z.mean(axis=0).astype(np.float32)
    feat_std = Z.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = (Z - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    # Xavier init
    W1 = (rng.uniform(-1, 1, (H, F)) * math.sqrt(6.0 / (F + H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (C, H)) * math.sqrt(6.0 / (H + C))).astype(np.float32)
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
            z, yy = Z[idx], y[idx]

            h = z @ W1.T + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2.T + b2
            g = softmax_grad(logits, yy)

            # backprop
            g_W2 = g.T @ h_relu + L2 * W2
            g_b2 = g.sum(axis=0)
            g_h = g @ W2
            g_h[h <= 0] = 0  # ReLU mask
            g_W1 = g_h.T @ z + L2 * W1
            g_b1 = g_h.sum(axis=0)
            grads = [g_W1, g_b1, g_W2, g_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Magic, F, H, C
    out = struct.pack("<4i", 0x53544D4C, F, H, C)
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
/* statmlp inference: ./infer weights.bin in.rec N
 * Each input record: 64 bytes. Output: 1 byte class (0 or 1).
 * Weight format: magic 0x53544D4C, int32 F, H, C; float32 feat_mean[F], feat_std[F],
 *   W1[H][F], b1[H], W2[C][H], b2[C] (all row-major, little-endian). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x53544D4C) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 20 || H != 32 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }

    size_t expected = 16 + (size_t)F * 4 * 2 + (size_t)H * F * 4 + H * 4 + (size_t)C * H * 4 + C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std  = feat_mean + F;
    const float *W1 = feat_std + F;
    const float *b1 = W1 + (size_t)H * F;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (size_t)C * H;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[20], hidden[32], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert to float
        float xf[64];
        for (int j = 0; j < 64; j++) xf[j] = (float)xi[j];

        // Compute 20 features
        // 0: mean
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xf[j];
        feat[0] = sum / 64.0f;

        // 1: std, 2: min, 3: max
        float mean = feat[0], var = 0.0f, mn = xf[0], mx = xf[0];
        for (int j = 0; j < 64; j++) {
            float d = xf[j] - mean; var += d * d;
            if (xf[j] < mn) mn = xf[j];
            if (xf[j] > mx) mx = xf[j];
        }
        feat[1] = sqrtf(var / 64.0f);
        feat[2] = mn;
        feat[3] = mx;
        feat[4] = mx - mn;

        // First differences (63)
        float d1[63];
        for (int j = 0; j < 63; j++) d1[j] = xf[j+1] - xf[j];

        // 5: mean abs d1, 6: std d1, 7: max d1, 8: min d1
        float sum_abs_d1 = 0.0f, sum_d1 = 0.0f, max_d1 = d1[0], min_d1 = d1[0];
        for (int j = 0; j < 63; j++) {
            sum_abs_d1 += fabsf(d1[j]);
            sum_d1 += d1[j];
            if (d1[j] > max_d1) max_d1 = d1[j];
            if (d1[j] < min_d1) min_d1 = d1[j];
        }
        feat[5] = sum_abs_d1 / 63.0f;
        float mean_d1 = sum_d1 / 63.0f, var_d1 = 0.0f;
        for (int j = 0; j < 63; j++) { float d = d1[j] - mean_d1; var_d1 += d * d; }
        feat[6] = sqrtf(var_d1 / 63.0f);
        feat[7] = max_d1;
        feat[8] = min_d1;

        // Second differences (62)
        float d2[62];
        for (int j = 0; j < 62; j++) d2[j] = d1[j+1] - d1[j];

        // 9: mean abs d2, 10: std d2, 11: max abs d2
        float sum_abs_d2 = 0.0f, sum_d2 = 0.0f, max_abs_d2 = fabsf(d2[0]);
        for (int j = 0; j < 62; j++) {
            float ad = fabsf(d2[j]);
            sum_abs_d2 += ad;
            sum_d2 += d2[j];
            if (ad > max_abs_d2) max_abs_d2 = ad;
        }
        feat[9] = sum_abs_d2 / 62.0f;
        float mean_d2 = sum_d2 / 62.0f, var_d2 = 0.0f;
        for (int j = 0; j < 62; j++) { float d = d2[j] - mean_d2; var_d2 += d * d; }
        feat[10] = sqrtf(var_d2 / 62.0f);
        feat[11] = max_abs_d2;

        // 12: spike score - max |x[i] - median(x[i-2..i+2])|
        float spike = 0.0f;
        for (int j = 2; j < 62; j++) {
            float window[5] = {xf[j-2], xf[j-1], xf[j], xf[j+1], xf[j+2]};
            // Simple median of 5
            for (int a = 0; a < 5; a++)
                for (int b = a+1; b < 5; b++)
                    if (window[a] > window[b]) { float t=window[a]; window[a]=window[b]; window[b]=t; }
            float med = window[2];
            float dev = fabsf(xf[j] - med);
            if (dev > spike) spike = dev;
        }
        feat[12] = spike;

        // 13: level shift |mean(first 32) - mean(last 32)|
        float sum1 = 0.0f, sum2 = 0.0f;
        for (int j = 0; j < 32; j++) sum1 += xf[j];
        for (int j = 32; j < 64; j++) sum2 += xf[j];
        feat[13] = fabsf(sum1/32.0f - sum2/32.0f);

        // 14: zero crossing rate of d1
        int zc = 0;
        for (int j = 0; j < 62; j++) if (d1[j] * d1[j+1] < 0) zc++;
        feat[14] = (float)zc / 62.0f;

        // 15: ZC rate diff between halves
        int zc1 = 0, zc2 = 0;
        for (int j = 0; j < 30; j++) if (d1[j] * d1[j+1] < 0) zc1++;
        for (int j = 31; j < 61; j++) if (d1[j] * d1[j+1] < 0) zc2++;
        feat[15] = fabsf((float)zc1/30.0f - (float)zc2/30.0f);

        // 16: autocorr lag 1
        float xc_sum = 0.0f, xc2_sum = 0.0f, ac_num = 0.0f;
        for (int j = 0; j < 64; j++) {
            float xc = xf[j] - mean;
            xc2_sum += xc * xc;
            if (j < 63) ac_num += xc * (xf[j+1] - mean);
        }
        feat[16] = (xc2_sum > 1e-6f) ? ac_num / xc2_sum : 0.0f;

        // 17: autocorr diff between halves
        float mean1 = sum1/32.0f, mean2 = sum2/32.0f;
        float ac_num1 = 0.0f, ac_den1 = 0.0f, ac_num2 = 0.0f, ac_den2 = 0.0f;
        for (int j = 0; j < 31; j++) {
            float xc = xf[j] - mean1;
            ac_den1 += xc * xc;
            ac_num1 += xc * (xf[j+1] - mean1);
        }
        for (int j = 32; j < 63; j++) {
            float xc = xf[j] - mean2;
            ac_den2 += xc * xc;
            ac_num2 += xc * (xf[j+1] - mean2);
        }
        float ac1 = (ac_den1 > 1e-6f) ? ac_num1 / ac_den1 : 0.0f;
        float ac2 = (ac_den2 > 1e-6f) ? ac_num2 / ac_den2 : 0.0f;
        feat[17] = fabsf(ac1 - ac2);

        // 18: spectral centroid approx
        float d1_abs_mean = sum_abs_d1 / 63.0f;
        float x_std = feat[1];
        feat[18] = (feat[14] * d1_abs_mean) / (x_std + 1e-6f);

        // 19: kurtosis of d1
        float kurt_sum = 0.0f;
        if (feat[6] > 1e-6f) {
            for (int j = 0; j < 63; j++) {
                float z = (d1[j] - mean_d1) / feat[6];
                float z2 = z * z; kurt_sum += z2 * z2;
            }
            feat[19] = kurt_sum / 63.0f - 3.0f;
        } else {
            feat[19] = 0.0f;
        }

        // Standardize features
        for (int f = 0; f < F; f++) feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];

        // Hidden layer: h = ReLU(feat @ W1.T + b1)
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            const float *w = W1 + (size_t)h * F;
            for (int f = 0; f < F; f++) acc += feat[f] * w[f];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }

        // Output layer: logits = hidden @ W2.T + b2
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            const float *w = W2 + (size_t)c * H;
            for (int h = 0; h < H; h++) acc += hidden[h] * w[h];
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```