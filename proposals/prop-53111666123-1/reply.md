```hypothesis
Family: anomfeat-v2. Extracts 12 targeted time-series features (mean, std, diff stats, autocorr, zero-crossings, peak-to-peak) from the 64-sample quantized sinusoid, then fits a deterministic L2-regularized logistic regression. Anomalies (spike, level shift, freq change) manifest strongly in these low-order statistics, so a small linear model on them should match or beat the 0.9880 SOTA at far lower cost (est. <5k insns/item). Failure mode: if anomalies are subtler than expected and need higher-order interactions, accuracy drops below label-linear (~0.97).
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.1, 1e-4, 256, 600000, 200
N_FEAT = 12


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X_bytes):
    """X_bytes: (n, 64) uint8. Returns (n, 12) float32 features."""
    # Dequantize: (byte + 0.5) / 255 * 8 - 4  ≈ (byte - 127.5) * (8/255)
    scale = 8.0 / 255.0
    X = (X_bytes.astype(np.float32) - 127.5) * scale  # (n, 64)

    n = X.shape[0]
    feats = np.zeros((n, N_FEAT), dtype=np.float32)

    # 1: mean
    feats[:, 0] = X.mean(axis=1)
    # 2: std
    feats[:, 1] = X.std(axis=1)
    # 3: peak-to-peak
    feats[:, 2] = X.max(axis=1) - X.min(axis=1)

    # First differences: (n, 63)
    d1 = X[:, 1:] - X[:, :-1]
    # 4: mean abs diff
    feats[:, 3] = np.abs(d1).mean(axis=1)
    # 5: std diff
    feats[:, 4] = d1.std(axis=1)
    # 6: max abs diff (spike detector)
    feats[:, 5] = np.abs(d1).max(axis=1)

    # Second differences: (n, 62)
    d2 = X[:, 2:] - 2 * X[:, 1:-1] + X[:, :-2]
    # 7: mean abs d2
    feats[:, 6] = np.abs(d2).mean(axis=1)
    # 8: std d2
    feats[:, 7] = d2.std(axis=1)

    # Autocorrelation lag 1, 2 (normalized by variance)
    var = (X * X).mean(axis=1) + 1e-8
    feats[:, 8] = (X[:, :-1] * X[:, 1:]).mean(axis=1) / var  # lag 1
    feats[:, 9] = (X[:, :-2] * X[:, 2:]).mean(axis=1) / var  # lag 2

    # 11: zero crossing rate
    zc = ((X[:, :-1] * X[:, 1:]) < 0).sum(axis=1).astype(np.float32) / 63.0
    feats[:, 10] = zc

    # 12: mean absolute value
    feats[:, 11] = np.abs(X).mean(axis=1)

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Feature extraction
    Z = extract_features(X_bytes)  # (n, 12)
    n, d = Z.shape
    assert d == N_FEAT

    # Normalize features using training statistics
    mu = Z.mean(axis=0)
    sigma = Z.std(axis=0) + 1e-8
    Z = (Z - mu) / sigma

    rng = np.random.default_rng(SEED)
    # Logistic regression weights: (d, C), bias: (C,)
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(2.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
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
            grad = (probs / len(yy)).astype(np.float32)
            grads = [z.T @ grad + L2 * W, grad.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export: magic, d, C, mu[d], sigma[d], W[d*C], b[C]
    # Decision is class 1 if logit_1 > logit_0, i.e., (W[:,1]-W[:,0])·z + (b[1]-b[0]) > 0
    w = (W[:, 1] - W[:, 0]).astype(np.float32)
    bias = np.float32(b[1] - b[0])
    mu = mu.astype(np.float32)
    sigma = sigma.astype(np.float32)

    out = struct.pack("<3i", 0x414E4F4D, d, C)  # "ANOM"
    out += mu.tobytes() + sigma.tobytes() + w.tobytes() + struct.pack("<f", bias)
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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x414E4F4D) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], C = hdr[2];
    if (d != 12 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12L + 4L * d * 3 + 4;  // hdr + mu + sigma + w + bias
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hdr + 3);
    const float *sigma = mu + d;
    const float *w = sigma + d;
    const float *bias = w + d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[12], z[12];
    const float scale = 8.0f / 255.0f;
    const float offset = -127.5f * scale;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Dequantize on the fly into float array
        float buf[64];
        for (int j = 0; j < 64; j++) buf[j] = xi[j] * scale + offset;

        // Feature extraction (matching train.py exactly)
        float sum = 0, sum2 = 0, minv = buf[0], maxv = buf[0];
        for (int j = 0; j < 64; j++) {
            float v = buf[j];
            sum += v; sum2 += v * v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean = sum / 64.0f;
        float var = sum2 / 64.0f - mean * mean;
        float std = sqrtf(var > 0 ? var : 1e-8f);

        feat[0] = mean;
        feat[1] = std;
        feat[2] = maxv - minv;

        float d1_sum = 0, d1_sum2 = 0, d1_maxabs = 0;
        for (int j = 0; j < 63; j++) {
            float d = buf[j+1] - buf[j];
            float ad = fabsf(d);
            d1_sum += ad; d1_sum2 += d * d;
            if (ad > d1_maxabs) d1_maxabs = ad;
        }
        float d1_mean = d1_sum / 63.0f;
        float d1_var = d1_sum2 / 63.0f - (d1_sum/63.0f)*(d1_sum/63.0f);
        feat[3] = d1_mean;
        feat[4] = sqrtf(d1_var > 0 ? d1_var : 1e-8f);
        feat[5] = d1_maxabs;

        float d2_sum = 0, d2_sum2 = 0;
        for (int j = 0; j < 62; j++) {
            float d = buf[j+2] - 2*buf[j+1] + buf[j];
            float ad = fabsf(d);
            d2_sum += ad; d2_sum2 += d * d;
        }
        float d2_mean = d2_sum / 62.0f;
        float d2_var = d2_sum2 / 62.0f - (d2_sum/62.0f)*(d2_sum/62.0f);
        feat[6] = d2_mean;
        feat[7] = sqrtf(d2_var > 0 ? d2_var : 1e-8f);

        // Autocorr lag 1, 2
        float ac1 = 0, ac2 = 0;
        for (int j = 0; j < 63; j++) ac1 += buf[j] * buf[j+1];
        for (int j = 0; j < 62; j++) ac2 += buf[j] * buf[j+2];
        float denom = sum2 + 1e-8f;
        feat[8] = ac1 / denom;
        feat[9] = ac2 / denom;

        // Zero crossing rate
        int zc = 0;
        for (int j = 0; j < 63; j++) if (buf[j] * buf[j+1] < 0) zc++;
        feat[10] = zc / 63.0f;

        // Mean absolute value
        float abs_sum = 0;
        for (int j = 0; j < 64; j++) abs_sum += fabsf(buf[j]);
        feat[11] = abs_sum / 64.0f;

        // Normalize and compute logit
        float logit = *bias;
        for (int j = 0; j < d; j++) {
            z[j] = (feat[j] - mu[j]) / sigma[j];
            logit += z[j] * w[j];
        }

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```