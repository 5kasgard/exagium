```hypothesis
Family: label-tsfeat (time-series feature extractor + small MLP).
Why: The raw 64 bytes are quantized sinusoids; anomalies (spike, level shift, frequency change) are temporal patterns poorly captured by per-byte linear models. Handcrafted features (stats, differences, autocorr, FFT magnitudes) compress the 64-byte window into ~30 discriminative features. A tiny MLP (H=16) on these features should beat label-linear significantly while keeping inference fast (few hundred FLOPs/item).
Failure: If dev accuracy <= label-linear, or inference cost > 2x label-linear.
```

```python
"""label-tsfeat: time-series feature extraction + 1-hidden-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only."""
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


def extract_features(X):
    """X: (n, 64) uint8. Returns (n, F) float32 features."""
    n = X.shape[0]
    x = X.astype(np.float32) / 255.0 * 8.0 - 4.0  # reverse quantization approx
    feats = []

    # Basic stats
    feats.append(x.mean(axis=1, keepdims=True))
    feats.append(x.std(axis=1, keepdims=True))
    feats.append(x.min(axis=1, keepdims=True))
    feats.append(x.max(axis=1, keepdims=True))
    feats.append((x.max(axis=1) - x.min(axis=1)).reshape(-1, 1))

    # First differences (derivative)
    dx = x[:, 1:] - x[:, :-1]
    feats.append(dx.mean(axis=1, keepdims=True))
    feats.append(dx.std(axis=1, keepdims=True))
    feats.append(np.abs(dx).max(axis=1, keepdims=True))  # spike indicator
    feats.append((dx ** 2).mean(axis=1, keepdims=True))

    # Second differences
    d2x = dx[:, 1:] - dx[:, :-1]
    feats.append(d2x.std(axis=1, keepdims=True))
    feats.append(np.abs(d2x).max(axis=1, keepdims=True))

    # Autocorrelation at lags 1,2,4,8
    for lag in (1, 2, 4, 8):
        if lag < 64:
            corr = (x[:, :-lag] * x[:, lag:]).mean(axis=1) / (x.var(axis=1) + 1e-6)
            feats.append(corr.reshape(-1, 1))

    # FFT magnitude at key frequencies (sinusoid + harmonics)
    # 64-point real FFT -> 33 bins. Use bins 1,2,3,4,5,8,16
    fft = np.fft.rfft(x, n=64, axis=1)
    mag = np.abs(fft)
    for b in (1, 2, 3, 4, 5, 8, 16):
        feats.append(mag[:, b:b+1])

    # Energy in high freq (bins 16-32) vs low freq (1-8)
    feats.append(mag[:, 16:].sum(axis=1, keepdims=True))
    feats.append(mag[:, 1:9].sum(axis=1, keepdims=True))

    # Piecewise means (level shift detection): 4 quarters
    for q in range(4):
        feats.append(x[:, q*16:(q+1)*16].mean(axis=1, keepdims=True))

    # Quarter mean differences
    qmeans = np.stack([x[:, q*16:(q+1)*16].mean(axis=1) for q in range(4)], axis=1)
    feats.append((qmeans[:, 1:] - qmeans[:, :-1]).std(axis=1, keepdims=True))

    Z = np.concatenate(feats, axis=1).astype(np.float32)
    # Standardize features
    mu = Z.mean(axis=0, keepdims=True)
    sd = Z.std(axis=0, keepdims=True) + 1e-6
    Z = (Z - mu) / sd
    return Z, mu.astype(np.float32), sd.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]

    Z, f_mu, f_sd = extract_features(X)
    n, F = Z.shape

    rng = np.random.default_rng(SEED)
    # MLP: F -> H (ReLU) -> C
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
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # softmax + cross-entropy grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # backward
            gh = g @ W2.T
            gh *= (a > 0)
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
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export weights: magic, d=64, H, C, F, f_mu[F], f_sd[F], W1[F*H], b1[H], W2[H*C], b2[C]
    magic = 0x54534631  # 'TSF1'
    out = struct.pack("<5i", magic, 64, H, C, F)
    out += f_mu.tobytes() + f_sd.tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-tsfeat inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1). */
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

/* Compute features for one 64-byte window (x in [0,255]) */
static void compute_features(const unsigned char *x, const float *f_mu, const float *f_sd, float *feat, int F) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = x[i] / 255.0f * 8.0f - 4.0f;

    int idx = 0;
    #define ADD(fval) do { feat[idx] = (fval - f_mu[idx]) / f_sd[idx]; idx++; } while(0)

    // Basic stats
    float sum = 0, sum2 = 0, xmin = 1e9, xmax = -1e9;
    for (int i = 0; i < 64; i++) {
        float v = xf[i];
        sum += v; sum2 += v*v;
        if (v < xmin) xmin = v;
        if (v > xmax) xmax = v;
    }
    float mean = sum / 64.0f;
    float var = sum2 / 64.0f - mean*mean;
    float std = sqrtf(var + 1e-6f);
    ADD(mean); ADD(std); ADD(xmin); ADD(xmax); ADD(xmax - xmin);

    // First differences
    float dx[63], dx_sum = 0, dx_sum2 = 0, dx_abs_max = 0;
    for (int i = 0; i < 63; i++) {
        dx[i] = xf[i+1] - xf[i];
        dx_sum += dx[i];
        dx_sum2 += dx[i]*dx[i];
        float adx = fabsf(dx[i]);
        if (adx > dx_abs_max) dx_abs_max = adx;
    }
    float dx_mean = dx_sum / 63.0f;
    float dx_var = dx_sum2 / 63.0f - dx_mean*dx_mean;
    ADD(dx_mean); ADD(sqrtf(dx_var + 1e-6f)); ADD(dx_abs_max); ADD(dx_sum2 / 63.0f);

    // Second differences
    float d2x_sum2 = 0, d2x_abs_max = 0;
    for (int i = 0; i < 62; i++) {
        float d2 = dx[i+1] - dx[i];
        d2x_sum2 += d2*d2;
        float ad2 = fabsf(d2);
        if (ad2 > d2x_abs_max) d2x_abs_max = ad2;
    }
    ADD(sqrtf(d2x_sum2 / 62.0f + 1e-6f)); ADD(d2x_abs_max);

    // Autocorrelation at lags 1,2,4,8
    for (int lag_idx = 0; lag_idx < 4; lag_idx++) {
        int lag = (lag_idx==0)?1:(lag_idx==1)?2:(lag_idx==2)?4:8;
        float corr_num = 0;
        for (int i = 0; i < 64-lag; i++) corr_num += xf[i] * xf[i+lag];
        corr_num /= (64-lag);
        float corr = corr_num / (var + 1e-6f);
        ADD(corr);
    }

    // FFT magnitudes (64-point real FFT, bins 1,2,3,4,5,8,16)
    // Manual DFT for these bins only
    for (int bin_idx = 0; bin_idx < 7; bin_idx++) {
        int b = (bin_idx==0)?1:(bin_idx==1)?2:(bin_idx==2)?3:(bin_idx==3)?4:(bin_idx==4)?5:(bin_idx==5)?8:16;
        float re = 0, im = 0;
        for (int i = 0; i < 64; i++) {
            float angle = 2.0f * M_PI * b * i / 64.0f;
            re += xf[i] * cosf(angle);
            im -= xf[i] * sinf(angle);
        }
        float mag = sqrtf(re*re + im*im);
        ADD(mag);
    }

    // High freq energy (bins 16-32) and low freq (1-8)
    float hi_sum = 0, lo_sum = 0;
    for (int b = 16; b <= 32; b++) {
        float re = 0, im = 0;
        for (int i = 0; i < 64; i++) {
            float angle = 2.0f * M_PI * b * i / 64.0f;
            re += xf[i] * cosf(angle);
            im -= xf[i] * sinf(angle);
        }
        hi_sum += sqrtf(re*re + im*im);
    }
    for (int b = 1; b <= 8; b++) {
        float re = 0, im = 0;
        for (int i = 0; i < 64; i++) {
            float angle = 2.0f * M_PI * b * i / 64.0f;
            re += xf[i] * cosf(angle);
            im -= xf[i] * sinf(angle);
        }
        lo_sum += sqrtf(re*re + im*im);
    }
    ADD(hi_sum); ADD(lo_sum);

    // Quarter means
    float qmean[4];
    for (int q = 0; q < 4; q++) {
        float qs = 0;
        for (int i = 0; i < 16; i++) qs += xf[q*16 + i];
        qmean[q] = qs / 16.0f;
        ADD(qmean[q]);
    }
    // Quarter mean diff std
    float qd_sum = 0, qd_sum2 = 0;
    for (int q = 0; q < 3; q++) {
        float d = qmean[q+1] - qmean[q];
        qd_sum += d; qd_sum2 += d*d;
    }
    float qd_mean = qd_sum / 3.0f;
    float qd_var = qd_sum2 / 3.0f - qd_mean*qd_mean;
    ADD(sqrtf(qd_var + 1e-6f));

    #undef ADD
    if (idx != F) { fprintf(stderr, "feature count mismatch %d vs %d\n", idx, F); exit(3); }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;

    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x54534631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], F = hd[4];
    if (d != 64 || C != 2 || H != 16 || F != 36) { fprintf(stderr, "bad header dims\n"); return 3; }

    long expected = 20L + 4L*(2*F + F*H + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *f_mu = (const float *)(hd + 5);
    const float *f_sd = f_mu + F;
    const float *W1 = f_sd + F;
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(F * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        compute_features(xi, f_mu, f_sd, feat, F);

        // Hidden layer: ReLU(W1^T feat + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int f = 0; f < F; f++) sum += feat[f] * W1[(long)f * H + h];
            hidden[h] = sum > 0 ? sum : 0;
        }
        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```