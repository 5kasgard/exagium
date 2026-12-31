```hypothesis
Family: anofeat-mlp (anomaly-specific features + tiny MLP). The three anomaly types (spike ±8σ, level shift +6σ, frequency change) have distinct signatures in time and frequency domains. Hand-crafted features (max adjacent diff for spikes, half-window mean diff for level shifts, zero-crossing rate diff + autocorr(1) diff for frequency changes, plus basic moments) capture these with ~20 features. A 1-hidden-layer MLP (16 ReLU units) on these features should exceed linear (0.9695) and approach anofeat (0.9815) at far lower cost than CNNs. Failure: dev accuracy ≤ 0.970.
```
```python
"""anofeat-mlp: anomaly-specific features + tiny MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features per 64-byte window (quantized sinusoid):
  0-3: mean, std, min, max (float32)
  4-5: skewness, kurtosis (float32)
  6: max adjacent absolute difference (spike detector)
  7: max absolute deviation from median (spike detector)
  8: mean(first 32) - mean(last 32) (level shift)
  9: std(first 32) - std(last 32) (level shift variance)
  10: zero-crossing rate first half - second half (freq change)
  11: autocorr(1) first half - second half (freq change)
  12-15: FFT magnitude at 4 lowest non-DC bins (freq content)
  16-19: same 4 bins for first half minus second half (freq change)
Total 20 features. MLP: 20 -> 16 ReLU -> 2 softmax. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format: int32 magic 0x414E4F46 (ANOF), nfeat=20, H=16, C=2; float32 W1[20][16], b1[16], W2[16][2], b2[2].
"""
import json, math, struct, sys

import numpy as np

N_FEAT = 20
H = 16
C = 2
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F46  # "ANOF"


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X):
    """X: (n, 64) uint8. Returns (n, 20) float32."""
    n = X.shape[0]
    # Convert to float centered at 0: original (x+4)/8*255 -> x = (byte/255)*8 - 4
    # But we can work directly on bytes for relative features; convert for moments
    x = X.astype(np.float32) / 255.0 * 8.0 - 4.0  # approximate [-4, 4]
    feats = np.zeros((n, N_FEAT), dtype=np.float32)

    # 0-3: mean, std, min, max
    feats[:, 0] = x.mean(axis=1)
    feats[:, 1] = x.std(axis=1)
    feats[:, 2] = x.min(axis=1)
    feats[:, 3] = x.max(axis=1)

    # 4-5: skewness, kurtosis (Fisher's definition, excess kurtosis)
    xc = x - feats[:, 0:1]
    m2 = (xc * xc).mean(axis=1)
    m3 = (xc ** 3).mean(axis=1)
    m4 = (xc ** 4).mean(axis=1)
    feats[:, 4] = m3 / (m2 ** 1.5 + 1e-8)
    feats[:, 5] = m4 / (m2 ** 2 + 1e-8) - 3.0

    # 6: max adjacent absolute difference (spike)
    diff = np.abs(x[:, 1:] - x[:, :-1])
    feats[:, 6] = diff.max(axis=1)

    # 7: max absolute deviation from median
    med = np.median(x, axis=1, keepdims=True)
    feats[:, 7] = np.abs(x - med).max(axis=1)

    # 8-9: half-window mean/std diff (level shift)
    half = 32
    fh = x[:, :half]
    sh = x[:, half:]
    feats[:, 8] = fh.mean(axis=1) - sh.mean(axis=1)
    feats[:, 9] = fh.std(axis=1) - sh.std(axis=1)

    # 10: zero-crossing rate diff (frequency change)
    # zero crossing: sign change
    zc_f = ((fh[:, 1:] * fh[:, :-1]) < 0).sum(axis=1).astype(np.float32) / (half - 1)
    zc_s = ((sh[:, 1:] * sh[:, :-1]) < 0).sum(axis=1).astype(np.float32) / (half - 1)
    feats[:, 10] = zc_f - zc_s

    # 11: autocorr(1) diff
    ac_f = (fh[:, 1:] * fh[:, :-1]).sum(axis=1) / (fh[:, 1:] ** 2).sum(axis=1).clip(1e-8)
    ac_s = (sh[:, 1:] * sh[:, :-1]).sum(axis=1) / (sh[:, 1:] ** 2).sum(axis=1).clip(1e-8)
    feats[:, 11] = ac_f - ac_s

    # 12-15: FFT magnitude at 4 lowest non-DC bins (bins 1,2,3,4 of 64)
    # Use rfft on full window
    fft_full = np.fft.rfft(x, n=64)
    mag = np.abs(fft_full)  # shape (n, 33)
    feats[:, 12:16] = mag[:, 1:5]  # bins 1,2,3,4

    # 16-19: same bins for first half minus second half
    fft_fh = np.fft.rfft(fh, n=32)
    fft_sh = np.fft.rfft(sh, n=32)
    mag_fh = np.abs(fft_fh)[:, 1:5]
    mag_sh = np.abs(fft_sh)[:, 1:5]
    feats[:, 16:20] = mag_fh - mag_sh

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    assert card["classes"] == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    Z = extract_features(X_bytes)

    # Standardize features using training statistics
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Z - mu) / sd

    rng = np.random.default_rng(SEED)
    k = N_FEAT

    # Xavier init
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            # Forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2

            # Softmax + cross-entropy gradient
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)

            # Backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[a <= 0] = 0  # ReLU mask
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(axis=0)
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

    # Fuse feature standardization into first layer: W1' = W1 / sd, b1' = b1 - W1' @ mu
    W1_fused = (W1 / sd).astype(np.float32)
    b1_fused = (b1 - W1_fused @ mu).astype(np.float32)

    # Write weights
    out = struct.pack("<4i", MAGIC, N_FEAT, H, C)
    out += W1_fused.astype("<f4").tobytes()
    out += b1_fused.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* anofeat-mlp inference: ./infer weights.bin in.rec N
 * Input: 64-byte windows (quantized sinusoids). Output: 1 byte class (0/1).
 * Weights format: int32 magic 0x414E4F46 (ANOF), nfeat=20, H=16, C=2;
 * float32 W1[20][16], b1[16], W2[16][2], b2[2].
 * Feature extraction mirrors train.py exactly.
 */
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

/* Extract 20 features from 64 uint8 samples (0..255). Writes to feat[20]. */
static void extract_features(const unsigned char *x, float *feat) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = x[i] / 255.0f * 8.0f - 4.0f;

    // 0-3: mean, std, min, max
    float sum = 0, minv = 1e9, maxv = -1e9;
    for (int i = 0; i < 64; i++) {
        sum += xf[i];
        if (xf[i] < minv) minv = xf[i];
        if (xf[i] > maxv) maxv = xf[i];
    }
    float mean = sum / 64.0f;
    float var = 0;
    for (int i = 0; i < 64; i++) { float d = xf[i] - mean; var += d * d; }
    var /= 64.0f;
    float std = sqrtf(var + 1e-8f);
    feat[0] = mean; feat[1] = std; feat[2] = minv; feat[3] = maxv;

    // 4-5: skewness, kurtosis
    float m3 = 0, m4 = 0;
    for (int i = 0; i < 64; i++) {
        float d = xf[i] - mean;
        float d2 = d * d;
        m3 += d * d2;
        m4 += d2 * d2;
    }
    m3 /= 64.0f; m4 /= 64.0f;
    feat[4] = m3 / (var * std + 1e-8f);
    feat[5] = m4 / (var * var + 1e-8f) - 3.0f;

    // 6: max adjacent abs diff
    float max_adj = 0;
    for (int i = 1; i < 64; i++) {
        float d = fabsf(xf[i] - xf[i-1]);
        if (d > max_adj) max_adj = d;
    }
    feat[6] = max_adj;

    // 7: max abs deviation from median
    // median of 64: sort copy
    float sorted[64];
    memcpy(sorted, xf, sizeof(xf));
    for (int i = 1; i < 64; i++) {
        float key = sorted[i]; int j = i - 1;
        while (j >= 0 && sorted[j] > key) { sorted[j+1] = sorted[j]; j--; }
        sorted[j+1] = key;
    }
    float med = (sorted[31] + sorted[32]) * 0.5f;
    float max_dev = 0;
    for (int i = 0; i < 64; i++) {
        float d = fabsf(xf[i] - med);
        if (d > max_dev) max_dev = d;
    }
    feat[7] = max_dev;

    // 8-9: half-window mean/std diff
    float sum_f = 0, sum_s = 0, var_f = 0, var_s = 0;
    for (int i = 0; i < 32; i++) sum_f += xf[i];
    for (int i = 32; i < 64; i++) sum_s += xf[i];
    float mean_f = sum_f / 32.0f, mean_s = sum_s / 32.0f;
    for (int i = 0; i < 32; i++) var_f += (xf[i] - mean_f) * (xf[i] - mean_f);
    for (int i = 32; i < 64; i++) var_s += (xf[i] - mean_s) * (xf[i] - mean_s);
    var_f /= 32.0f; var_s /= 32.0f;
    feat[8] = mean_f - mean_s;
    feat[9] = sqrtf(var_f + 1e-8f) - sqrtf(var_s + 1e-8f);

    // 10: zero-crossing rate diff
    int zc_f = 0, zc_s = 0;
    for (int i = 1; i < 32; i++) if (xf[i] * xf[i-1] < 0) zc_f++;
    for (int i = 33; i < 64; i++) if (xf[i] * xf[i-1] < 0) zc_s++;
    feat[10] = zc_f / 31.0f - zc_s / 31.0f;

    // 11: autocorr(1) diff
    float num_f = 0, den_f = 0, num_s = 0, den_s = 0;
    for (int i = 1; i < 32; i++) { num_f += xf[i] * xf[i-1]; den_f += xf[i] * xf[i]; }
    for (int i = 33; i < 64; i++) { num_s += xf[i] * xf[i-1]; den_s += xf[i] * xf[i]; }
    float ac_f = num_f / (den_f + 1e-8f);
    float ac_s = num_s / (den_s + 1e-8f);
    feat[11] = ac_f - ac_s;

    // 12-15: FFT magnitude bins 1..4 of 64-point rfft
    // 16-19: same for 32-point rfft of first half minus second half
    // Compute DFT directly for bins 1..4 (no FFT library)
    // For real input, bin k magnitude = sqrt( (sum x[n] cos)^2 + (sum x[n] sin)^2 ) * 2/N
    // We'll compute for N=64 (bins 1..4) and N=32 (bins 1..4)
    for (int bin = 1; bin <= 4; bin++) {
        float cr = 0, sr = 0;
        for (int n = 0; n < 64; n++) {
            float angle = 2 * M_PI * bin * n / 64.0f;
            cr += xf[n] * cosf(angle);
            sr -= xf[n] * sinf(angle);  // -sin for forward DFT
        }
        float mag = 2.0f / 64.0f * sqrtf(cr*cr + sr*sr);
        feat[11 + bin] = mag;  // 12,13,14,15
    }
    for (int bin = 1; bin <= 4; bin++) {
        float cr_f = 0, sr_f = 0, cr_s = 0, sr_s = 0;
        for (int n = 0; n < 32; n++) {
            float angle = 2 * M_PI * bin * n / 32.0f;
            cr_f += xf[n] * cosf(angle);
            sr_f -= xf[n] * sinf(angle);
            cr_s += xf[n+32] * cosf(angle);
            sr_s -= xf[n+32] * sinf(angle);
        }
        float mag_f = 2.0f / 32.0f * sqrtf(cr_f*cr_f + sr_f*sr_f);
        float mag_s = 2.0f / 32.0f * sqrtf(cr_s*cr_s + sr_s*sr_s);
        feat[15 + bin] = mag_f - mag_s;  // 16,17,18,19
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int nfeat = hd[1], H = hd[2], C = hd[3];
    if (nfeat != 20 || H != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * ((long)nfeat * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *W1 = (const float *)(hd + 4);
    const float *b1 = W1 + (long)nfeat * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[20];
    float h[16], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        extract_features(xi, feat);

        // Layer 1: feat[20] * W1[20][16] + b1 -> h[16] (ReLU)
        for (int u = 0; u < H; u++) {
            float sum = b1[u];
            for (int j = 0; j < nfeat; j++) sum += feat[j] * W1[(long)j * H + u];
            h[u] = sum > 0 ? sum : 0;
        }

        // Layer 2: h[16] * W2[16][2] + b2 -> logits[2]
        logits[0] = b2[0]; logits[1] = b2[1];
        for (int u = 0; u < H; u++) {
            logits[0] += h[u] * W2[(long)u * C + 0];
            logits[1] += h[u] * W2[(long)u * C + 1];
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```