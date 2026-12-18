```hypothesis
Family: label-anomfeat (handcrafted temporal features + small MLP).
Why: The anomalies (spikes, level shifts, frequency changes) are temporal patterns poorly captured by per-byte linear models. A fixed set of 22 statistical/temporal features (moments, differences, zero-crossings, autocorrelations, half-window comparisons) summarizes each 64-sample window; a 32-unit ReLU MLP on top adds minimal cost (~1k MACs) while modeling non-linear interactions. This should beat label-linear on dev accuracy at similar CPU cost.
Failure sign: Dev accuracy <= label-linear baseline, or inference >2x label-linear instructions/item.
```
```python
"""label-anomfeat: handcrafted temporal features + 1-hidden-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy+stdlib only.
Features (22): mean, std, max, min, ptp, diff1_mean, diff1_std, diff1_max, diff1_min,
diff1_abs_mean, diff1_zcr, diff2_mean, diff2_std, diff2_max, diff2_min,
half_mean_diff, half_std_ratio, autocorr1, autocorr2, diff1_energy, diff2_energy, skew, kurtosis.
MLP: 22 -> 32 ReLU -> 2 softmax. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic 0x414E4F4D, n_feat, H, C; float32 feat_mean[n], feat_std[n], W1[n][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys
import numpy as np

H = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # 'ANOM'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(bytes_arr):
    # (x+4)/8*255 -> x = byte/255*8 - 4
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0


def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 22) float32 features"""
    n = X_bytes.shape[0]
    X = dequantize(X_bytes)  # (n, 64) float32
    feats = np.zeros((n, 22), dtype=np.float32)

    # Basic stats
    feats[:, 0] = X.mean(axis=1)
    feats[:, 1] = X.std(axis=1)
    feats[:, 2] = X.max(axis=1)
    feats[:, 3] = X.min(axis=1)
    feats[:, 4] = feats[:, 2] - feats[:, 3]  # peak-to-peak

    # First differences
    d1 = X[:, 1:] - X[:, :-1]  # (n, 63)
    feats[:, 5] = d1.mean(axis=1)
    feats[:, 6] = d1.std(axis=1)
    feats[:, 7] = d1.max(axis=1)
    feats[:, 8] = d1.min(axis=1)
    feats[:, 9] = np.abs(d1).mean(axis=1)
    # Zero-crossing rate of d1
    d1_sign = np.sign(d1)
    zcr = (d1_sign[:, 1:] != d1_sign[:, :-1]).sum(axis=1) / 62.0
    feats[:, 10] = zcr

    # Second differences
    d2 = d1[:, 1:] - d1[:, :-1]  # (n, 62)
    feats[:, 11] = d2.mean(axis=1)
    feats[:, 12] = d2.std(axis=1)
    feats[:, 13] = d2.max(axis=1)
    feats[:, 14] = d2.min(axis=1)

    # Half-window comparison (level shift)
    half = 32
    first_half = X[:, :half]
    second_half = X[:, half:]
    feats[:, 15] = second_half.mean(axis=1) - first_half.mean(axis=1)
    feats[:, 16] = second_half.std(axis=1) / (first_half.std(axis=1) + 1e-8)

    # Autocorrelation at lag 1, 2
    x_centered = X - X.mean(axis=1, keepdims=True)
    var = (x_centered ** 2).mean(axis=1) + 1e-8
    feats[:, 17] = (x_centered[:, 1:] * x_centered[:, :-1]).mean(axis=1) / var
    feats[:, 18] = (x_centered[:, 2:] * x_centered[:, :-2]).mean(axis=1) / var

    # Energy in differences
    feats[:, 19] = (d1 ** 2).mean(axis=1)
    feats[:, 20] = (d2 ** 2).mean(axis=1)

    # Skewness and kurtosis
    std = X.std(axis=1, keepdims=True) + 1e-8
    z = (X - X.mean(axis=1, keepdims=True)) / std
    feats[:, 21] = (z ** 3).mean(axis=1)  # skew
    # excess kurtosis
    feats[:, 22] = (z ** 4).mean(axis=1) - 3.0

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    Z = extract_features(X_bytes).astype(np.float32)  # (n, 22)
    n, k = Z.shape
    assert k == 22

    # Feature normalization (z-score)
    feat_mean = Z.mean(axis=0).astype(np.float32)
    feat_std = Z.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z_norm = (Z - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    # Xavier init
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
            z, yy = Z_norm[idx], y[idx]
            # Forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            # Backward
            gh = (g @ W2.T) * (a > 0)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(0),
                h.T @ g + L2 * W2,
                g.sum(0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights
    out = struct.pack("<4i", MAGIC, k, H, C)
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
/* label-anomfeat inference: ./infer weights.bin in.rec N
 * 22 handcrafted features from 64-byte window -> 32 ReLU -> 2 softmax -> argmax.
 * Weights format: magic 0x414E4F4D, n_feat, H, C; float32 feat_mean[n], feat_std[n], W1[n][H], b1[H], W2[H][C], b2[C]. */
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

// Dequantize lookup: byte -> (byte/255.0)*8.0 - 4.0
static float dequant_lut[256];
static void init_dequant() {
    for (int i = 0; i < 256; i++) dequant_lut[i] = (i / 255.0f) * 8.0f - 4.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    init_dequant();

    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], H = hd[2], C = hd[3];
    if (n_feat != 22 || H != 32 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }

    // Expected weight size
    long expected = 16
        + 4L * n_feat * 2          // feat_mean, feat_std
        + 4L * n_feat * H          // W1
        + 4L * H                   // b1
        + 4L * H * C               // W2
        + 4L * C;                  // b2
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *feat_mean = p; p += n_feat;
    const float *feat_std = p; p += n_feat;
    const float *W1 = p; p += (long)n_feat * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += (long)H * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float X[64];
    float d1[63], d2[62];
    float feat[22];
    float feat_norm[22];
    float hidden[32];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Dequantize
        for (int j = 0; j < 64; j++) X[j] = dequant_lut[xi[j]];

        // --- Feature extraction (matches train.py) ---
        // Basic stats
        float sum = 0, sum2 = 0, maxv = -1e9, minv = 1e9;
        for (int j = 0; j < 64; j++) {
            float v = X[j];
            sum += v; sum2 += v * v;
            if (v > maxv) maxv = v;
            if (v < minv) minv = v;
        }
        float mean = sum / 64.0f;
        float variance = sum2 / 64.0f - mean * mean;
        float std = sqrtf(variance > 0 ? variance : 1e-8f);
        feat[0] = mean;
        feat[1] = std;
        feat[2] = maxv;
        feat[3] = minv;
        feat[4] = maxv - minv;

        // First differences
        float d1_sum = 0, d1_sum2 = 0, d1_max = -1e9, d1_min = 1e9, d1_abs_sum = 0;
        for (int j = 0; j < 63; j++) {
            float v = X[j + 1] - X[j];
            d1[j] = v;
            d1_sum += v; d1_sum2 += v * v;
            if (v > d1_max) d1_max = v;
            if (v < d1_min) d1_min = v;
            d1_abs_sum += fabsf(v);
        }
        feat[5] = d1_sum / 63.0f;
        float d1_var = d1_sum2 / 63.0f - feat[5] * feat[5];
        feat[6] = sqrtf(d1_var > 0 ? d1_var : 1e-8f);
        feat[7] = d1_max;
        feat[8] = d1_min;
        feat[9] = d1_abs_sum / 63.0f;

        // Zero-crossing rate of d1
        int zcr_count = 0;
        for (int j = 0; j < 62; j++) {
            float a = d1[j], b = d1[j + 1];
            if ((a >= 0 && b < 0) || (a < 0 && b >= 0)) zcr_count++;
        }
        feat[10] = zcr_count / 62.0f;

        // Second differences
        float d2_sum = 0, d2_sum2 = 0, d2_max = -1e9, d2_min = 1e9;
        for (int j = 0; j < 62; j++) {
            float v = d1[j + 1] - d1[j];
            d2[j] = v;
            d2_sum += v; d2_sum2 += v * v;
            if (v > d2_max) d2_max = v;
            if (v < d2_min) d2_min = v;
        }
        feat[11] = d2_sum / 62.0f;
        float d2_var = d2_sum2 / 62.0f - feat[11] * feat[11];
        feat[12] = sqrtf(d2_var > 0 ? d2_var : 1e-8f);
        feat[13] = d2_max;
        feat[14] = d2_min;

        // Half-window comparison
        float sum_first = 0, sum2_first = 0, sum_second = 0, sum2_second = 0;
        for (int j = 0; j < 32; j++) {
            float v = X[j];
            sum_first += v; sum2_first += v * v;
        }
        for (int j = 32; j < 64; j++) {
            float v = X[j];
            sum_second += v; sum2_second += v * v;
        }
        float mean_first = sum_first / 32.0f;
        float mean_second = sum_second / 32.0f;
        float var_first = sum2_first / 32.0f - mean_first * mean_first;
        float var_second = sum2_second / 32.0f - mean_second * mean_second;
        float std_first = sqrtf(var_first > 0 ? var_first : 1e-8f);
        float std_second = sqrtf(var_second > 0 ? var_second : 1e-8f);
        feat[15] = mean_second - mean_first;
        feat[16] = std_second / (std_first + 1e-8f);

        // Autocorrelation lag 1, 2
        float ac1_num = 0, ac2_num = 0, ac_den = 0;
        for (int j = 0; j < 64; j++) {
            float c = X[j] - mean;
            ac_den += c * c;
            if (j < 63) ac1_num += c * (X[j + 1] - mean);
            if (j < 62) ac2_num += c * (X[j + 2] - mean);
        }
        feat[17] = (ac_den > 0) ? ac1_num / ac_den : 0;
        feat[18] = (ac_den > 0) ? ac2_num / ac_den : 0;

        // Energy in differences
        feat[19] = d1_sum2 / 63.0f;
        feat[20] = d2_sum2 / 62.0f;

        // Skewness and kurtosis
        float skew_sum = 0, kurt_sum = 0;
        for (int j = 0; j < 64; j++) {
            float z = (X[j] - mean) / std;
            skew_sum += z * z * z;
            kurt_sum += z * z * z * z;
        }
        feat[21] = skew_sum / 64.0f;
        feat[22] = kurt_sum / 64.0f - 3.0f;

        // Normalize features
        for (int f = 0; f < 22; f++) {
            feat_norm[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        }

        // MLP forward: 22 -> 32 ReLU -> 2
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int f = 0; f < n_feat; f++) {
                acc += feat_norm[f] * W1[(long)f * H + h];
            }
            hidden[h] = acc > 0 ? acc : 0;
        }
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) {
                acc += hidden[h] * W2[(long)h * C + c];
            }
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```