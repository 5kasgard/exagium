```hypothesis
Family: featmlp (feature-based MLP). The three anomaly types (spike, level shift, frequency change) produce distinct signatures in simple time-series statistics (max differences, autocorrelations, zero-crossings, energy ratios). A small MLP on 16 handcrafted features captures non-linear interactions missed by linear models while keeping inference extremely cheap (only 16 features + two tiny matrix multiplies). This avoids the high cost of per-byte lookup tables or full convolutions. Failure: dev accuracy ≤ 0.9695 (label-linear best) or instructions/item > 51793 (current best cost).
```

```python
import json, math, struct, sys
import numpy as np

# ------------------------------------------------------------
# Feature extraction (must match infer.c exactly)
# ------------------------------------------------------------
def extract_features(bytes64: np.ndarray) -> np.ndarray:
    """bytes64: uint8[64] -> float32[16]"""
    x = (bytes64.astype(np.float32) / 255.0) * 8.0 - 4.0   # map to approx [-4,4]
    n = 64
    # 1 mean
    mean = x.mean()
    # 2 std
    std = x.std()
    # 3 max_abs
    max_abs = np.max(np.abs(x))
    # differences
    diff1 = x[1:] - x[:-1]                 # 63
    diff2 = x[2:] - 2*x[1:-1] + x[:-2]     # 62
    # 4 max_abs_diff1
    max_abs_diff1 = np.max(np.abs(diff1))
    # 5 max_abs_diff2
    max_abs_diff2 = np.max(np.abs(diff2))
    # 6,7,8 autocorrelations
    xx = np.sum(x * x)
    if xx > 0:
        autocorr1 = np.sum(x[1:] * x[:-1]) / xx
        autocorr2 = np.sum(x[2:] * x[:-2]) / xx
        autocorr3 = np.sum(x[3:] * x[:-3]) / xx
    else:
        autocorr1 = autocorr2 = autocorr3 = 0.0
    # 9 zero_crossings
    zero_cross = np.sum(x[1:] * x[:-1] < 0).astype(np.float32)
    # 10 mean_abs_diff1
    mean_abs_diff1 = np.mean(np.abs(diff1))
    # 11 mean_abs_diff2
    mean_abs_diff2 = np.mean(np.abs(diff2))
    # 12 skew, 13 kurtosis
    if std > 0:
        z = (x - mean) / std
        skew = np.mean(z * z * z)
        kurt = np.mean(z * z * z * z) - 3.0
    else:
        skew = 0.0
        kurt = 0.0
    # 14 energy_high (sum of squared first differences)
    energy_high = np.sum(diff1 * diff1)
    # 15 energy_low (sum of squared local averages)
    low = (x[1:] + x[:-1]) * 0.5
    energy_low = np.sum(low * low)
    # 16 std of first differences
    std_diff1 = np.std(diff1)

    feats = np.array([
        mean, std, max_abs, max_abs_diff1, max_abs_diff2,
        autocorr1, autocorr2, autocorr3,
        zero_cross, mean_abs_diff1, mean_abs_diff2,
        skew, kurt, energy_high, energy_low, std_diff1
    ], dtype=np.float32)
    return feats

# ------------------------------------------------------------
# Record I/O (same as example)
# ------------------------------------------------------------
def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

# ------------------------------------------------------------
# Main training
# ------------------------------------------------------------
def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    assert card["classes"] == 2
    C = card["classes"]
    F = 16          # number of features
    H = 16          # hidden units

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Extract features
    X_feats = np.stack([extract_features(X_bytes[i]) for i in range(n)])   # (n, F)

    # Normalize features (z-score)
    feat_mean = X_feats.mean(axis=0).astype(np.float32)
    feat_std  = X_feats.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    X = (X_feats - feat_mean) / feat_std   # (n, F) float32

    # Deterministic RNG
    SEED = 1
    rng = np.random.default_rng(SEED)

    # Xavier init
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Hyperparameters
    LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X[idx], y[idx]
            # forward
            a = z @ W1 + b1                 # (batch, H)
            h = np.maximum(a, 0)
            logits = h @ W2 + b2            # (batch, C)
            # softmax cross-entropy gradient
            max_logits = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(len(yy)), yy] -= 1.0
            grad_logits /= len(yy)
            # backprop
            grad_W2 = h.T @ grad_logits + L2 * W2
            grad_b2 = np.sum(grad_logits, axis=0)
            grad_h = grad_logits @ W2.T
            grad_h[a <= 0] = 0
            grad_W1 = z.T @ grad_h + L2 * W1
            grad_b1 = np.sum(grad_h, axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # --------------------------------------------------------
    # Write weights.bin
    # Format: magic, F, H, C (int32)
    #         feat_mean[F], feat_std[F] (float32)
    #         W1[F*H], b1[H], W2[H*C], b2[C] (float32)
    # --------------------------------------------------------
    magic = 0x464D4C50   # "FMLP"
    out = struct.pack("<4i", magic, F, H, C)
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
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MAGIC 0x464D4C50   // "FMLP"
#define F 16
#define H 16
#define C 2

// ------------------------------------------------------------
// File slurping & record handling (same as example)
// ------------------------------------------------------------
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

// ------------------------------------------------------------
// Feature extraction (must match train.py exactly)
// ------------------------------------------------------------
static void compute_features(const unsigned char *bytes64, float *feat) {
    // convert to float [-4,4]
    float x[64];
    for (int i = 0; i < 64; i++) {
        x[i] = (bytes64[i] / 255.0f) * 8.0f - 4.0f;
    }

    // 1 mean
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0f;

    // 2 std, 3 max_abs
    float std = 0.0f, max_abs = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = x[i] - mean;
        std += d * d;
        float ax = fabsf(x[i]);
        if (ax > max_abs) max_abs = ax;
    }
    std = sqrtf(std / 64.0f);

    // differences
    float diff1[63], diff2[62];
    for (int i = 0; i < 63; i++) diff1[i] = x[i+1] - x[i];
    for (int i = 0; i < 62; i++) diff2[i] = x[i+2] - 2.0f*x[i+1] + x[i];

    // 4 max_abs_diff1
    float max_abs_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float ad = fabsf(diff1[i]);
        if (ad > max_abs_diff1) max_abs_diff1 = ad;
    }
    // 5 max_abs_diff2
    float max_abs_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float ad = fabsf(diff2[i]);
        if (ad > max_abs_diff2) max_abs_diff2 = ad;
    }

    // 6,7,8 autocorrelations
    float xx = 0.0f;
    for (int i = 0; i < 64; i++) xx += x[i] * x[i];
    float autocorr1 = 0.0f, autocorr2 = 0.0f, autocorr3 = 0.0f;
    if (xx > 0.0f) {
        for (int i = 0; i < 63; i++) autocorr1 += x[i+1] * x[i];
        for (int i = 0; i < 62; i++) autocorr2 += x[i+2] * x[i];
        for (int i = 0; i < 61; i++) autocorr3 += x[i+3] * x[i];
        autocorr1 /= xx; autocorr2 /= xx; autocorr3 /= xx;
    }

    // 9 zero_crossings
    float zero_cross = 0.0f;
    for (int i = 0; i < 63; i++) if (x[i+1] * x[i] < 0.0f) zero_cross += 1.0f;

    // 10 mean_abs_diff1
    float mean_abs_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) mean_abs_diff1 += fabsf(diff1[i]);
    mean_abs_diff1 /= 63.0f;

    // 11 mean_abs_diff2
    float mean_abs_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) mean_abs_diff2 += fabsf(diff2[i]);
    mean_abs_diff2 /= 62.0f;

    // 12 skew, 13 kurtosis
    float skew = 0.0f, kurt = 0.0f;
    if (std > 0.0f) {
        for (int i = 0; i < 64; i++) {
            float z = (x[i] - mean) / std;
            float z2 = z * z;
            skew += z * z2;
            kurt += z2 * z2;
        }
        skew /= 64.0f;
        kurt = kurt / 64.0f - 3.0f;
    }

    // 14 energy_high
    float energy_high = 0.0f;
    for (int i = 0; i < 63; i++) energy_high += diff1[i] * diff1[i];

    // 15 energy_low
    float energy_low = 0.0f;
    for (int i = 0; i < 63; i++) {
        float low = (x[i+1] + x[i]) * 0.5f;
        energy_low += low * low;
    }

    // 16 std_diff1
    float std_diff1 = 0.0f;
    if (63 > 0) {
        float m = 0.0f;
        for (int i = 0; i < 63; i++) m += diff1[i];
        m /= 63.0f;
        for (int i = 0; i < 63; i++) {
            float d = diff1[i] - m;
            std_diff1 += d * d;
        }
        std_diff1 = sqrtf(std_diff1 / 63.0f);
    }

    feat[0] = mean;
    feat[1] = std;
    feat[2] = max_abs;
    feat[3] = max_abs_diff1;
    feat[4] = max_abs_diff2;
    feat[5] = autocorr1;
    feat[6] = autocorr2;
    feat[7] = autocorr3;
    feat[8] = zero_cross;
    feat[9] = mean_abs_diff1;
    feat[10] = mean_abs_diff2;
    feat[11] = skew;
    feat[12] = kurt;
    feat[13] = energy_high;
    feat[14] = energy_low;
    feat[15] = std_diff1;
}

// ------------------------------------------------------------
// Main inference
// ------------------------------------------------------------
int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int f = hd[1], h = hd[2], c = hd[3];
    if (f != F || h != H || c != C) { fprintf(stderr, "bad weights dims\n"); return 3; }

    // expected size: 16 (header) + 4*F*2 (mean,std) + 4*(F*H + H + H*C + C)
    long expected = 16 + 4L * (2*F + F*H + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std  = feat_mean + F;
    const float *W1 = feat_std + F;
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers for forward pass
    float feat[F];
    float hidden[H];
    float logits[C];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // compute features
        compute_features(xi, feat);

        // normalize
        for (int j = 0; j < F; j++) {
            feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        }

        // hidden layer: ReLU(W1^T * feat + b1)
        for (int j = 0; j < H; j++) {
            float sum = b1[j];
            for (int i_ = 0; i_ < F; i_++) sum += feat[i_] * W1[i_ * H + j];
            hidden[j] = sum > 0.0f ? sum : 0.0f;
        }

        // output layer
        for (int cl = 0; cl < C; cl++) {
            float sum = b2[cl];
            for (int j = 0; j < H; j++) sum += hidden[j] * W2[j * C + cl];
            logits[cl] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int cl = 1; cl < C; cl++) if (logits[cl] > logits[best]) best = (unsigned char)cl;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```