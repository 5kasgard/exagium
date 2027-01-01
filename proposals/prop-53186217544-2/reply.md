```hypothesis
Family: anomtemp (anomaly temporal features). The anomalies are spike (±8σ), level shift (+6σ), and frequency change in 64-sample sinusoids. A small set of handcrafted temporal features (differences, local statistics, zero-crossings) captures these patterns efficiently. A logistic regression on these features should exceed linear accuracy at far lower cost. Failure: dev accuracy ≤ label-linear (≈0.97) or instruction count ≥ 10k/item.
```
```python
"""anomtemp: temporal features + logistic regression for anomaly detection.
Features per 64-byte window (quantized ordinal): mean, std, 1st diff (mean, std, max, min), 
2nd diff (mean, std, max, min), left/right half mean diff, zero-crossing rate, 
zero-crossing rate of 1st diff. Total 14 features. Z-scored per feature on train.
Logistic regression with Adam (lr=3e-3, L2=1e-4, batch=64, epochs=ceil(600000/n) capped 100).
Exports: magic 0x4154454D, d=14, H=0, C=2; float32 T[14][256] (lookup not used, kept for compat), 
b1[14] (feature scaler: mean, std), W1[14][2], b1[2] (classifier)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x4154454D  # 'META' little-endian
FEAT_DIM = 14


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):
    """X: (n, 64) uint8. Returns (n, FEAT_DIM) float32."""
    n = X.shape[0]
    x = X.astype(np.float32) / 255.0 * 8.0 - 4.0  # inverse quantize approx
    feats = np.zeros((n, FEAT_DIM), np.float32)

    # 0: mean
    feats[:, 0] = x.mean(axis=1)
    # 1: std
    feats[:, 1] = x.std(axis=1)

    # 1st differences
    d1 = x[:, 1:] - x[:, :-1]  # (n, 63)
    feats[:, 2] = d1.mean(axis=1)
    feats[:, 3] = d1.std(axis=1)
    feats[:, 4] = d1.max(axis=1)
    feats[:, 5] = d1.min(axis=1)

    # 2nd differences
    d2 = d1[:, 1:] - d1[:, :-1]  # (n, 62)
    feats[:, 6] = d2.mean(axis=1)
    feats[:, 7] = d2.std(axis=1)
    feats[:, 8] = d2.max(axis=1)
    feats[:, 9] = d2.min(axis=1)

    # 10: left/right half mean diff (level shift)
    feats[:, 10] = x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1)

    # 11: zero-crossing rate of signal
    zc = ((x[:, 1:] * x[:, :-1]) < 0).sum(axis=1).astype(np.float32)
    feats[:, 11] = zc / 63.0

    # 12: zero-crossing rate of 1st diff (frequency change proxy)
    zc_d1 = ((d1[:, 1:] * d1[:, :-1]) < 0).sum(axis=1).astype(np.float32)
    feats[:, 12] = zc_d1 / 62.0

    # 13: max absolute value (spike magnitude)
    feats[:, 13] = np.abs(x).max(axis=1)

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Extract features
    Z = extract_features(X_raw)  # (n, 14)
    n, k = Z.shape
    assert k == FEAT_DIM

    # Z-score features on training data
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (Z - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    # Logistic regression: W1[k, C], b1[C]
    W1 = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Softmax gradient
            S = z @ W1 + b1
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export weights
    # Format: magic, d, H, C; then T[d][256] (dummy, all zeros), b1_scaler[2*d] (mean, std), W1[k][C], b1_clf[C]
    # We repurpose T as dummy (14x256=3584 floats), b1 as scaler params (28 floats), then classifier weights.
    # infer.c will read d=14, H=0, C=2, W=C=2. It expects T[d*256*W] + b1[W] + (if H) W2 + b2.
    # With H=0: T size = d*256*C, b1 size = C, then W1[C][C]? No, label-linear uses W=d*256*W + W.
    # Let's match label-linear exactly: magic, d, H, C; T[d][256][W], b1[W]; if H: W2[H][C], b2[C].
    # For H=0, W=C. So T is d*256*C, b1 is C, then W1 is k*C? No, label-linear packs per-byte lookup tables.
    # Actually label-linear encodes per-byte: for each input byte position j and value v, a W-dim vector.
    # Then infer sums over j: acc[w] = b1[w] + sum_j T[j][v][w].
    # Then if H=0, acc is logits (size C). So T[j][v] is the contribution of byte j=value v to each class.
    # That's a linear model on one-hot bytes. But we want linear on our 14 features.
    # We need a different format. Let's define our own magic and have infer.c handle it.
    # Simpler: Use the same format but make d=14 (features), and T is identity? No.
    # Better: Write custom format. infer.c will check magic and parse accordingly.

    # Our format: MAGIC, FEAT_DIM, 0, 2; 
    # float32 feat_mean[14], feat_std[14];
    # float32 W1[14][2], b1_clf[2];
    # No T table.
    out = struct.pack("<4i", MAGIC, FEAT_DIM, 0, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* anomtemp infer: ./infer weights.bin in.rec N
 * Weights format: magic(0x4154454D), d=14, H=0, C=2;
 * float32 feat_mean[14], feat_std[14], W1[14][2], b1[2].
 * Input: 64-byte records. Output: 1 byte class (0/1). */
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

static float fast_inv_sqrt(float x) {
    // approximate 1/sqrt(x) for normalization safety
    return 1.0f / sqrtf(x);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x4154454D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 14 || H != 0 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    // Expected size: 16 + 14*4*4 (mean,std,W1,b1) = 16 + 224 = 240 bytes
    if (nw != 16 + 14 * 4 * sizeof(float)) { fprintf(stderr, "bad weights size %ld\n", nw); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std  = feat_mean + 14;
    const float *W1        = feat_std + 14;   // 14 x 2
    const float *b1        = W1 + 28;         // 2

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[14];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Dequantize: (v + 0.5) / 255 * 8 - 4  ≈ (v / 255.0 * 8) - 4
        // But train used: x = X.astype(np.float32) / 255.0 * 8.0 - 4.0
        // So: x = (v / 255.0) * 8.0 - 4.0
        float xf[64];
        for (int j = 0; j < 64; j++) {
            xf[j] = xi[j] * (8.0f / 255.0f) - 4.0f;
        }

        // Feature 0: mean
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xf[j];
        feats[0] = sum / 64.0f;

        // Feature 1: std
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xf[j] - feats[0]; var += d * d; }
        feats[1] = sqrtf(var / 64.0f);

        // 1st differences
        float d1[63];
        for (int j = 0; j < 63; j++) d1[j] = xf[j+1] - xf[j];
        float d1_sum = 0.0f, d1_var = 0.0f, d1_max = -1e9f, d1_min = 1e9f;
        for (int j = 0; j < 63; j++) {
            d1_sum += d1[j];
            if (d1[j] > d1_max) d1_max = d1[j];
            if (d1[j] < d1_min) d1_min = d1[j];
        }
        float d1_mean = d1_sum / 63.0f;
        for (int j = 0; j < 63; j++) { float d = d1[j] - d1_mean; d1_var += d * d; }
        feats[2] = d1_mean;
        feats[3] = sqrtf(d1_var / 63.0f);
        feats[4] = d1_max;
        feats[5] = d1_min;

        // 2nd differences
        float d2[62];
        for (int j = 0; j < 62; j++) d2[j] = d1[j+1] - d1[j];
        float d2_sum = 0.0f, d2_var = 0.0f, d2_max = -1e9f, d2_min = 1e9f;
        for (int j = 0; j < 62; j++) {
            d2_sum += d2[j];
            if (d2[j] > d2_max) d2_max = d2[j];
            if (d2[j] < d2_min) d2_min = d2[j];
        }
        float d2_mean = d2_sum / 62.0f;
        for (int j = 0; j < 62; j++) { float d = d2[j] - d2_mean; d2_var += d * d; }
        feats[6] = d2_mean;
        feats[7] = sqrtf(d2_var / 62.0f);
        feats[8] = d2_max;
        feats[9] = d2_min;

        // 10: left/right half mean diff
        float left_sum = 0.0f, right_sum = 0.0f;
        for (int j = 0; j < 32; j++) left_sum += xf[j];
        for (int j = 32; j < 64; j++) right_sum += xf[j];
        feats[10] = left_sum / 32.0f - right_sum / 32.0f;

        // 11: zero-crossing rate of signal
        int zc = 0;
        for (int j = 0; j < 63; j++) if (xf[j] * xf[j+1] < 0.0f) zc++;
        feats[11] = zc / 63.0f;

        // 12: zero-crossing rate of 1st diff
        int zc_d1 = 0;
        for (int j = 0; j < 62; j++) if (d1[j] * d1[j+1] < 0.0f) zc_d1++;
        feats[12] = zc_d1 / 62.0f;

        // 13: max absolute value
        float max_abs = 0.0f;
        for (int j = 0; j < 64; j++) { float a = fabsf(xf[j]); if (a > max_abs) max_abs = a; }
        feats[13] = max_abs;

        // Normalize features
        for (int f = 0; f < 14; f++) {
            feats[f] = (feats[f] - feat_mean[f]) * (feat_std[f] > 0 ? 1.0f / feat_std[f] : 0.0f);
        }

        // Linear classification: logits = feats @ W1 + b1
        logits[0] = b1[0];
        logits[1] = b1[1];
        for (int f = 0; f < 14; f++) {
            logits[0] += feats[f] * W1[f * 2 + 0];
            logits[1] += feats[f] * W1[f * 2 + 1];
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```