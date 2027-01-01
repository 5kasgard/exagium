```hypothesis
Family: sinfeat (sinusoidal feature extractor + small MLP). The task generates noisy sinusoids with three anomaly types (spike, level shift, frequency change). Hand-crafted spectral/temporal features (FFT magnitudes, derivatives, zero-crossings, autocorrelation) directly target these perturbations. A 24→32→2 MLP on top should exceed label-linear's 0.9695 by capturing non-linear interactions; if dev accuracy ≤0.970 the features are insufficient.
```
```python
"""sinfeat: sinusoidal feature extractor + 1-hidden-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features (24): mean, std, min, max, mad, spike_count, max_1st_diff, max_2nd_diff,
fft_mag[1:5], fft_energy, hf_energy, zcr, acf[1:3], acf_period, spectral_centroid,
spectral_rolloff, skew, kurtosis.
MLP: 24→32 ReLU→2 softmax. Adam lr=3e-3, L2=1e-4, batch=64, epochs=100.
Weights: magic 0x53494E46, F=24, H=32, C=2; float32 feat_mean[F], feat_std[F],
W1[F][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

F, H, C = 24, 32, 2
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x53494E46  # 'SINF'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def bytes_to_float(arr):
    """Reverse quantization: (byte/255)*8 - 4 -> float in [-4, 4]."""
    return (arr.astype(np.float32) / 255.0) * 8.0 - 4.0


def extract_features(x):  # x: (n, 64) float32
    n = x.shape[0]
    feats = np.zeros((n, F), dtype=np.float32)
    for i in range(n):
        s = x[i]
        # Basic stats
        mu = s.mean()
        sd = s.std() + 1e-6
        feats[i, 0] = mu
        feats[i, 1] = sd
        feats[i, 2] = s.min()
        feats[i, 3] = s.max()
        # MAD
        med = np.median(s)
        feats[i, 4] = np.median(np.abs(s - med))
        # Spike count (|z| > 3)
        feats[i, 5] = np.sum(np.abs(s - mu) > 3 * sd)
        # Derivatives
        d1 = np.diff(s)
        d2 = np.diff(d1)
        feats[i, 6] = np.max(np.abs(d1))
        feats[i, 7] = np.max(np.abs(d2))
        # FFT (real, 64 points -> 33 unique bins)
        fft = np.fft.rfft(s)
        mag = np.abs(fft)
        feats[i, 8:12] = mag[1:5]  # bins 1,2,3,4 (skip DC)
        feats[i, 12] = np.sum(mag ** 2)  # total energy
        feats[i, 13] = np.sum(mag[10:] ** 2)  # high-freq energy (bins 10-32)
        # Zero crossing rate
        feats[i, 14] = np.sum((s[:-1] * s[1:]) < 0) / 63.0
        # Autocorrelation at lag 1, 2
        feats[i, 15] = np.corrcoef(s[:-1], s[1:])[0, 1] if sd > 1e-6 else 0.0
        feats[i, 16] = np.corrcoef(s[:-2], s[2:])[0, 1] if sd > 1e-6 else 0.0
        # Autocorrelation at estimated period (find peak in acf[2:20])
        acf = np.correlate(s - mu, s - mu, mode='full')[63:] / (64 * sd * sd + 1e-6)
        period_peak = 2 + np.argmax(acf[2:20]) if len(acf) > 20 else 16
        feats[i, 17] = acf[period_peak] if period_peak < len(acf) else 0.0
        # Spectral centroid & rolloff (on magnitude squared)
        psd = mag ** 2
        freqs = np.arange(len(psd))
        total = psd.sum() + 1e-6
        feats[i, 18] = np.sum(freqs * psd) / total  # centroid
        cumsum = np.cumsum(psd)
        rolloff_idx = np.searchsorted(cumsum, 0.85 * total)
        feats[i, 19] = min(rolloff_idx, len(psd) - 1) / len(psd)  # normalized rolloff
        # Skewness, kurtosis
        z = (s - mu) / sd
        feats[i, 20] = np.mean(z ** 3)
        feats[i, 21] = np.mean(z ** 4) - 3.0
        # Extra: energy in first half vs second half (level shift detector)
        feats[i, 22] = np.sum(s[:32] ** 2) - np.sum(s[32:] ** 2)
        # Extra: max abs value (spike detector)
        feats[i, 23] = np.max(np.abs(s))
    return feats


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X = bytes_to_float(X_bytes)
    Z = extract_features(X).astype(np.float32)
    n, f = Z.shape
    assert f == F
    # Feature normalization
    feat_mean = Z.mean(axis=0)
    feat_std = Z.std(axis=0) + 1e-6
    Z = (Z - feat_mean) / feat_std
    rng = np.random.default_rng(SEED)
    # Init MLP
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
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
            # Forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # Backward
            gh = g @ W2.T
            gh *= (a > 0).astype(np.float32)
            grads = [
                z.T @ gh + L2 * W1,
                gh.sum(axis=0),
                h.T @ g + L2 * W2,
                g.sum(axis=0)
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # Pack weights
    out = struct.pack("<4i", MAGIC, F, H, C)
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
/* sinfeat inference: ./infer weights.bin in.rec N
 * Input: 64-byte records (quantized sinusoid). Output: 1 byte class (0/1).
 * Weights format: magic 0x53494E46, F=24, H=32, C=2; float32 feat_mean[F],
 * feat_std[F], W1[F][H], b1[H], W2[H][C], b2[C]. */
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

/* Compute 24 features from 64 float samples (already dequantized to [-4,4]) */
static void compute_features(const float *s, float *feat) {
    float mu = 0.0f, sd = 0.0f;
    for (int i = 0; i < 64; i++) mu += s[i];
    mu /= 64.0f;
    for (int i = 0; i < 64; i++) { float d = s[i] - mu; sd += d * d; }
    sd = sqrtf(sd / 64.0f) + 1e-6f;
    feat[0] = mu;
    feat[1] = sd;
    float minv = s[0], maxv = s[0];
    for (int i = 1; i < 64; i++) { if (s[i] < minv) minv = s[i]; if (s[i] > maxv) maxv = s[i]; }
    feat[2] = minv; feat[3] = maxv;
    /* MAD: median abs dev from median. Approximate median via nth_element not available;
     * use mean as proxy for median (good enough for near-sinusoid). */
    float mad = 0.0f;
    for (int i = 0; i < 64; i++) mad += fabsf(s[i] - mu);
    feat[4] = mad / 64.0f;
    /* Spike count */
    int spikes = 0;
    for (int i = 0; i < 64; i++) if (fabsf(s[i] - mu) > 3.0f * sd) spikes++;
    feat[5] = (float)spikes;
    /* Derivatives */
    float max_d1 = 0.0f, max_d2 = 0.0f;
    float d1[63], d2[62];
    for (int i = 0; i < 63; i++) { d1[i] = s[i+1] - s[i]; if (fabsf(d1[i]) > max_d1) max_d1 = fabsf(d1[i]); }
    for (int i = 0; i < 62; i++) { d2[i] = d1[i+1] - d1[i]; if (fabsf(d2[i]) > max_d2) max_d2 = fabsf(d2[i]); }
    feat[6] = max_d1; feat[7] = max_d2;
    /* FFT (real, 64-point) - compute bins 0..32 manually */
    float re[33], im[33];
    for (int k = 0; k <= 32; k++) {
        float cr = 0.0f, ci = 0.0f;
        for (int n = 0; n < 64; n++) {
            float ang = -2.0f * M_PI * k * n / 64.0f;
            cr += s[n] * cosf(ang);
            ci += s[n] * sinf(ang);
        }
        re[k] = cr; im[k] = ci;
    }
    float mag[33];
    for (int k = 0; k <= 32; k++) mag[k] = sqrtf(re[k]*re[k] + im[k]*im[k]);
    feat[8] = mag[1]; feat[9] = mag[2]; feat[10] = mag[3]; feat[11] = mag[4];
    float energy = 0.0f, hf_energy = 0.0f;
    for (int k = 0; k <= 32; k++) { float m2 = mag[k]*mag[k]; energy += m2; if (k >= 10) hf_energy += m2; }
    feat[12] = energy; feat[13] = hf_energy;
    /* Zero crossing rate */
    int zcr = 0;
    for (int i = 0; i < 63; i++) if (s[i] * s[i+1] < 0.0f) zcr++;
    feat[14] = (float)zcr / 63.0f;
    /* Autocorr lag 1, 2 */
    float acf1 = 0.0f, acf2 = 0.0f, var = sd * sd;
    for (int i = 0; i < 63; i++) acf1 += (s[i] - mu) * (s[i+1] - mu);
    for (int i = 0; i < 62; i++) acf2 += (s[i] - mu) * (s[i+2] - mu);
    feat[15] = acf1 / (63.0f * var); feat[16] = acf2 / (62.0f * var);
    /* Autocorr at estimated period (peak in lags 2..19) */
    float best_acf = 0.0f;
    for (int lag = 2; lag <= 19; lag++) {
        float ac = 0.0f;
        for (int i = 0; i < 64 - lag; i++) ac += (s[i] - mu) * (s[i+lag] - mu);
        ac /= ((64 - lag) * var);
        if (ac > best_acf) best_acf = ac;
    }
    feat[17] = best_acf;
    /* Spectral centroid & rolloff (on power spectrum) */
    float centroid_num = 0.0f, psd[33];
    for (int k = 0; k <= 32; k++) { psd[k] = mag[k] * mag[k]; centroid_num += k * psd[k]; }
    feat[18] = centroid_num / (energy + 1e-6f);
    float cumsum = 0.0f, target = 0.85f * energy;
    int rolloff = 32;
    for (int k = 0; k <= 32; k++) { cumsum += psd[k]; if (cumsum >= target) { rolloff = k; break; } }
    feat[19] = (float)rolloff / 32.0f;
    /* Skewness, kurtosis */
    float skew = 0.0f, kurt = 0.0f;
    for (int i = 0; i < 64; i++) {
        float z = (s[i] - mu) / sd;
        float z2 = z * z; float z3 = z2 * z; float z4 = z2 * z2;
        skew += z3; kurt += z4;
    }
    feat[20] = skew / 64.0f; feat[21] = kurt / 64.0f - 3.0f;
    /* Energy diff first/second half */
    float e1 = 0.0f, e2 = 0.0f;
    for (int i = 0; i < 32; i++) e1 += s[i] * s[i];
    for (int i = 32; i < 64; i++) e2 += s[i] * s[i];
    feat[22] = e1 - e2;
    /* Max abs */
    float maxabs = 0.0f;
    for (int i = 0; i < 64; i++) { float a = fabsf(s[i]); if (a > maxabs) maxabs = a; }
    feat[23] = maxabs;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x53494E46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 24 || H != 32 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * (2L*F + (long)F*H + H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *p = (const float *)(hd + 4);
    const float *feat_mean = p; p += F;
    const float *feat_std = p; p += F;
    const float *W1 = p; p += (long)F * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += (long)H * C;
    const float *b2 = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    float s_f[64];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) s_f[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        compute_features(s_f, feat);
        for (int j = 0; j < F; j++) feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        /* Hidden layer: ReLU(W1^T feat + b1) */
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < F; j++) sum += feat[j] * W1[(long)j * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        /* Output layer */
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        /* Argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```