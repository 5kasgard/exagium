```hypothesis
Family: statmlp (statistical features + small MLP). The 64-sample windows are quantized noisy sinusoids; anomalies (spike, level shift, frequency change) manifest as distinct changes in mean, variance, autocorrelation, and higher moments. A small MLP on 10 handcrafted statistical features (mean, std, skew, kurtosis, acf@1,2, zero-crossing rate, min, max, range) captures these non-linear interactions better than linear models on raw bytes, while remaining extremely fast (≈1K instructions/item). If dev accuracy ≤0.970 (label-linear level), the features are insufficient.
```
```python
"""statmlp: statistical features + 1-hidden-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Features: mean, std, skew, kurtosis, acf1, acf2, zcr, min, max, range (10 dims).
Hidden: 16 ReLU units. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Export: magic(0x53544D31), K, H, C; float32 mean[K], std[K], W1[K,H], b1[H], W2[H,C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
K = 10  # number of features

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n, d = X.shape
    assert d == 64
    x = X.astype(np.float32)
    # Centered moments
    mean = x.mean(axis=1)  # (n,)
    xc = x - mean[:, None]
    m2 = (xc * xc).sum(axis=1)
    m3 = (xc * xc * xc).sum(axis=1)
    m4 = (xc * xc * xc * xc).sum(axis=1)
    std = np.sqrt(m2 / d)
    skew = np.where(std > 0, m3 / d / (std ** 3), 0.0)
    kurt = np.where(std > 0, m4 / d / (std ** 4), 0.0)
    # Autocorrelation at lag 1 and 2
    acf1 = (x[:, :-1] * x[:, 1:]).sum(axis=1)
    acf2 = (x[:, :-2] * x[:, 2:]).sum(axis=1)
    # Normalize autocorr: (acf - d*mean^2) / m2
    acf1 = np.where(m2 > 0, (acf1 - d * mean * mean) / m2, 0.0)
    acf2 = np.where(m2 > 0, (acf2 - d * mean * mean) / m2, 0.0)
    # Zero crossing rate on centered signal
    zcr = ((xc[:, :-1] * xc[:, 1:]) < 0).sum(axis=1).astype(np.float32) / (d - 1)
    # Min, max, range
    xmin = x.min(axis=1)
    xmax = x.max(axis=1)
    xrange = xmax - xmin
    # Stack features: mean, std, skew, kurt, acf1, acf2, zcr, min, max, range
    feats = np.column_stack([mean, std, skew, kurt, acf1, acf2, zcr, xmin, xmax, xrange])
    return feats.astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    # Extract features
    F = extract_features(X)  # (n, K)
    n, K_ = F.shape
    assert K_ == K
    # Normalize features on training set
    f_mean = F.mean(axis=0)
    f_std = F.std(axis=0)
    f_std = np.where(f_std > 1e-6, f_std, 1.0)
    F_norm = (F - f_mean) / f_std
    # MLP init
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (K, H)) * math.sqrt(6.0 / K)).astype(np.float32)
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
            z, yy = F_norm[idx], y[idx]
            # Forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # Softmax + cross-entropy gradient
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(len(yy)), yy] -= 1.0
            grad_logits /= len(yy)
            # Backward
            grad_W2 = h.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_h = grad_logits @ W2.T
            grad_h[a <= 0] = 0  # ReLU mask
            grad_W1 = z.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    # Export weights
    # Magic: 0x53544D31 ('S','T','M','1')
    out = struct.pack("<4i", 0x53544D31, K, H, C)
    out += f_mean.astype("<f4").tobytes()
    out += f_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* statmlp: statistical features + 1-hidden-layer MLP for anomaly detection.
 * ./infer weights.bin in.rec N
 * Weights format: magic(0x53544D31), K, H, C (int32); float32 mean[K], std[K], W1[K*H], b1[H], W2[H*C], b2[C].
 * Input: 64-byte records. Output: 1-byte class per record. */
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
    if (nw < 16 || hd[0] != 0x53544D31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int K = hd[1], H = hd[2], C = hd[3];
    if (K != 10 || H != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (K + K + (long)K*H + H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *f_mean = (const float *)(hd + 4);
    const float *f_std = f_mean + K;
    const float *W1 = f_std + K;
    const float *b1 = W1 + (long)K * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * K);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // Compute features from 64 bytes
        float sum = 0.0f;
        for (int j = 0; j < 64; j++) sum += xi[j];
        float mean = sum / 64.0f;
        // Centered moments
        float m2 = 0.0f, m3 = 0.0f, m4 = 0.0f;
        float xmin = 255.0f, xmax = 0.0f;
        for (int j = 0; j < 64; j++) {
            float xc = xi[j] - mean;
            float xc2 = xc * xc;
            m2 += xc2;
            m3 += xc2 * xc;
            m4 += xc2 * xc2;
            if (xi[j] < xmin) xmin = xi[j];
            if (xi[j] > xmax) xmax = xi[j];
        }
        float std = sqrtf(m2 / 64.0f);
        float skew = (std > 1e-6f) ? (m3 / 64.0f) / (std * std * std) : 0.0f;
        float kurt = (std > 1e-6f) ? (m4 / 64.0f) / (std * std * std * std) : 0.0f;
        // Autocorrelation lag 1 and 2
        float acf1 = 0.0f, acf2 = 0.0f;
        for (int j = 0; j < 63; j++) acf1 += xi[j] * xi[j + 1];
        for (int j = 0; j < 62; j++) acf2 += xi[j] * xi[j + 2];
        float mean2 = mean * mean;
        acf1 = (m2 > 1e-6f) ? (acf1 - 64.0f * mean2) / m2 : 0.0f;
        acf2 = (m2 > 1e-6f) ? (acf2 - 64.0f * mean2) / m2 : 0.0f;
        // Zero crossing rate on centered signal
        int zcr_count = 0;
        for (int j = 0; j < 63; j++) {
            float xc1 = xi[j] - mean;
            float xc2 = xi[j + 1] - mean;
            if (xc1 * xc2 < 0.0f) zcr_count++;
        }
        float zcr = zcr_count / 63.0f;
        float xrange = xmax - xmin;
        // Feature vector: mean, std, skew, kurt, acf1, acf2, zcr, min, max, range
        feat[0] = mean; feat[1] = std; feat[2] = skew; feat[3] = kurt;
        feat[4] = acf1; feat[5] = acf2; feat[6] = zcr;
        feat[7] = xmin; feat[8] = xmax; feat[9] = xrange;
        // Normalize
        for (int j = 0; j < K; j++) {
            feat[j] = (feat[j] - f_mean[j]) / f_std[j];
        }
        // Hidden layer: ReLU(W1^T * feat + b1)
        for (int h = 0; h < H; h++) {
            float sum_h = b1[h];
            for (int j = 0; j < K; j++) {
                sum_h += feat[j] * W1[(long)j * H + h];
            }
            hidden[h] = sum_h > 0.0f ? sum_h : 0.0f;
        }
        // Output layer: W2^T * hidden + b2
        for (int c = 0; c < C; c++) {
            float sum_c = b2[c];
            for (int h = 0; h < H; h++) {
                sum_c += hidden[h] * W2[(long)h * C + c];
            }
            logits[c] = sum_c;
        }
        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```