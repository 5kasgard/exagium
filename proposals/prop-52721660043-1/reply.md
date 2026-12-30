```hypothesis
Family: feat-log (handcrafted features + logistic regression). The anomaly task uses 64-sample quantized sinusoids where anomalies are spikes, level shifts, or frequency changes. A small set of 16 time/frequency-domain features (mean, std, diffs, autocorr, FFT bins, spectral ratio) captures these signatures. Logistic regression on normalized features should reach >0.98 accuracy with ~5k instructions/item (feature extract + 16x2 dot product), beating label-linear's 0.9695 at far lower cost. Failure: accuracy ≤0.97 or feature extraction too slow.
```

```python
"""feat-log: handcrafted features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Exports: magic 0x46454154, n_feat, n_classes; float32 feat_mean[n_feat], feat_std[n_feat], W[n_feat][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FEAT = 16
MAGIC = 0x46454154  # "FEAT"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def bytes_to_float(arr):
    """Convert 0..255 bytes back to approx [-4, 4] float."""
    return (arr.astype(np.float32) / 255.0) * 8.0 - 4.0


def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8 -> (n, 16) float32 features."""
    n = X_bytes.shape[0]
    X = bytes_to_float(X_bytes)
    feats = np.zeros((n, N_FEAT), dtype=np.float32)

    # 0: mean, 1: std, 2: min, 3: max, 4: range
    feats[:, 0] = X.mean(axis=1)
    feats[:, 1] = X.std(axis=1)
    feats[:, 2] = X.min(axis=1)
    feats[:, 3] = X.max(axis=1)
    feats[:, 4] = feats[:, 3] - feats[:, 2]

    # First differences
    d1 = np.diff(X, axis=1)  # (n, 63)
    feats[:, 5] = d1.mean(axis=1)
    feats[:, 6] = d1.std(axis=1)
    feats[:, 7] = np.abs(d1).max(axis=1)

    # Second differences
    d2 = np.diff(d1, axis=1)  # (n, 62)
    feats[:, 8] = d2.mean(axis=1)
    feats[:, 9] = d2.std(axis=1)
    feats[:, 10] = np.abs(d2).max(axis=1)

    # Autocorrelation at lag 1, 2
    x = X - X.mean(axis=1, keepdims=True)
    var = (x * x).mean(axis=1) + 1e-8
    feats[:, 11] = (x[:, :-1] * x[:, 1:]).mean(axis=1) / var  # lag 1
    feats[:, 12] = (x[:, :-2] * x[:, 2:]).mean(axis=1) / var  # lag 2

    # FFT: magnitude at bin 1 (fundamental), bin 2; high-freq ratio
    # Use real FFT on 64 samples -> 33 bins (0..32)
    fft = np.fft.rfft(X, axis=1)  # (n, 33) complex
    mag = np.abs(fft)
    total_energy = (mag * mag).sum(axis=1) + 1e-8
    feats[:, 13] = mag[:, 1]  # fundamental
    feats[:, 14] = mag[:, 2]  # 2nd harmonic
    # High frequency energy (bins 16..32) / total
    feats[:, 15] = (mag[:, 16:] * mag[:, 16:]).sum(axis=1) / total_energy

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    # Extract features
    Z = extract_features(X_bytes)
    n, k = Z.shape
    assert k == N_FEAT

    # Normalize features using training statistics
    feat_mean = Z.mean(axis=0).astype(np.float32)
    feat_std = Z.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = ((Z - feat_mean) / feat_std).astype(np.float32)

    # Logistic regression (softmax for C=2)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Softmax gradient
            logits = z @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)

            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)

            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, n_feat, C, feat_mean[16], feat_std[16], W[16*2], b[2]
    out = struct.pack("<3i", MAGIC, N_FEAT, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feat-log inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0 or 1). */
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

/* Extract 16 features from 64 bytes (0..255 -> [-4,4]) */
static void extract_features(const unsigned char *x, float *feat, const float *fmean, const float *fstd) {
    float X[64];
    for (int i = 0; i < 64; i++) X[i] = (x[i] / 255.0f) * 8.0f - 4.0f;

    // 0: mean, 1: std, 2: min, 3: max, 4: range
    float sum = 0.0f, minv = X[0], maxv = X[0];
    for (int i = 0; i < 64; i++) {
        sum += X[i];
        if (X[i] < minv) minv = X[i];
        if (X[i] > maxv) maxv = X[i];
    }
    float mean = sum / 64.0f;
    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = X[i] - mean; var += d * d; }
    var /= 64.0f;
    float std = sqrtf(var + 1e-8f);
    feat[0] = (mean - fmean[0]) / fstd[0];
    feat[1] = (std - fmean[1]) / fstd[1];
    feat[2] = (minv - fmean[2]) / fstd[2];
    feat[3] = (maxv - fmean[3]) / fstd[3];
    feat[4] = ((maxv - minv) - fmean[4]) / fstd[4];

    // First differences (63)
    float d1[63], sum_d1 = 0.0f, max_abs_d1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        d1[i] = X[i+1] - X[i];
        sum_d1 += d1[i];
        float ad = fabsf(d1[i]);
        if (ad > max_abs_d1) max_abs_d1 = ad;
    }
    float mean_d1 = sum_d1 / 63.0f;
    float var_d1 = 0.0f;
    for (int i = 0; i < 63; i++) { float d = d1[i] - mean_d1; var_d1 += d * d; }
    var_d1 /= 63.0f;
    feat[5] = (mean_d1 - fmean[5]) / fstd[5];
    feat[6] = (sqrtf(var_d1 + 1e-8f) - fmean[6]) / fstd[6];
    feat[7] = (max_abs_d1 - fmean[7]) / fstd[7];

    // Second differences (62)
    float d2[62], sum_d2 = 0.0f, max_abs_d2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        d2[i] = d1[i+1] - d1[i];
        sum_d2 += d2[i];
        float ad = fabsf(d2[i]);
        if (ad > max_abs_d2) max_abs_d2 = ad;
    }
    float mean_d2 = sum_d2 / 62.0f;
    float var_d2 = 0.0f;
    for (int i = 0; i < 62; i++) { float d = d2[i] - mean_d2; var_d2 += d * d; }
    var_d2 /= 62.0f;
    feat[8] = (mean_d2 - fmean[8]) / fstd[8];
    feat[9] = (sqrtf(var_d2 + 1e-8f) - fmean[9]) / fstd[9];
    feat[10] = (max_abs_d2 - fmean[10]) / fstd[10];

    // Autocorrelation lag 1, 2
    float ac1 = 0.0f, ac2 = 0.0f;
    for (int i = 0; i < 63; i++) ac1 += (X[i] - mean) * (X[i+1] - mean);
    for (int i = 0; i < 62; i++) ac2 += (X[i] - mean) * (X[i+2] - mean);
    ac1 /= (63.0f * var + 1e-8f);
    ac2 /= (62.0f * var + 1e-8f);
    feat[11] = (ac1 - fmean[11]) / fstd[11];
    feat[12] = (ac2 - fmean[12]) / fstd[12];

    // FFT: simple DFT for bins 1, 2, and high-freq energy (bins 16..32)
    // Real DFT: X[k] = sum_n x[n] * exp(-2*pi*i*k*n/64)
    // We only need magnitude at k=1,2 and sum of squares for k=16..32
    float re1 = 0.0f, im1 = 0.0f, re2 = 0.0f, im2 = 0.0f;
    float high_energy = 0.0f, total_energy = 0.0f;
    for (int n = 0; n < 64; n++) {
        float xn = X[n];
        total_energy += xn * xn;
        float angle1 = -2.0f * 3.14159265358979323846f * 1.0f * n / 64.0f;
        float angle2 = -2.0f * 3.14159265358979323846f * 2.0f * n / 64.0f;
        re1 += xn * cosf(angle1);
        im1 += xn * -sinf(angle1);
        re2 += xn * cosf(angle2);
        im2 += xn * -sinf(angle2);
    }
    float mag1 = sqrtf(re1*re1 + im1*im1);
    float mag2 = sqrtf(re2*re2 + im2*im2);

    // High frequency bins 16..32: sum of squared magnitudes
    // Parseval: sum |X[k]|^2 = 64 * sum |x[n]|^2, but we compute directly for k=16..32
    for (int k = 16; k <= 32; k++) {
        float re = 0.0f, im = 0.0f;
        for (int n = 0; n < 64; n++) {
            float angle = -2.0f * 3.14159265358979323846f * k * n / 64.0f;
            re += X[n] * cosf(angle);
            im += X[n] * -sinf(angle);
        }
        high_energy += re*re + im*im;
    }
    // Normalize by total energy (sum of all bins = 64 * total_energy)
    float ratio = high_energy / (64.0f * total_energy + 1e-8f);
    feat[13] = (mag1 - fmean[13]) / fstd[13];
    feat[14] = (mag2 - fmean[14]) / fstd[14];
    feat[15] = (ratio - fmean[15]) / fstd[15];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x46454154) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], C = hd[2];
    if (n_feat != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    // Expected size: 12 + 4*(16+16+16*2+2) = 12 + 4*66 = 276
    if (nw != 12 + 4L * (16 + 16 + 16*2 + 2)) { fprintf(stderr, "bad weights size %ld\n", nw); return 3; }

    const float *fmean = (const float *)(hd + 3);
    const float *fstd = fmean + 16;
    const float *W = fstd + 16;
    const float *b = W + 32;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        extract_features(xi, feat, fmean, fstd);
        // logits = feat @ W + b
        logits[0] = b[0]; logits[1] = b[1];
        for (int f = 0; f < 16; f++) {
            logits[0] += feat[f] * W[f * 2 + 0];
            logits[1] += feat[f] * W[f * 2 + 1];
        }
        // argmax (first max wins)
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```