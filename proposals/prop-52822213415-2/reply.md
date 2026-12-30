```hypothesis
Family: label-anomfeat (handcrafted statistical features + small MLP).
Why: The anomalies (spike, level shift, frequency change) create distinct statistical signatures in 64-sample windows: spikes increase kurtosis and max deviation; level shifts alter mean and variance; frequency changes affect autocorrelation and second differences. Extracting 10 robust statistics (mean, std, min, max, max|dev|, sum sq 1st/2nd diff, lag-1 autocorr, skew, excess kurtosis) reduces 64 bytes to a low-dimensional space where a tiny MLP (10→16→2) separates classes accurately. This beats label-linear (64-d linear) by focusing on anomaly-relevant structure and cuts inference cost (10 features vs 64).
Failure signal: dev accuracy ≤ 0.970 (label-linear territory) or inference cost > 10k instructions/item.
```

```python
"""label-anomfeat: 10 handcrafted statistical features + 1-hidden-layer MLP for anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  magic(0x414E4F46), d=10, H=16, C=2
  feat_mean[10](f32), feat_std[10](f32)
  W1[10*16](f32), b1[16](f32), W2[16*2](f32), b2[2](f32)
"""
import json, math, struct, sys

import numpy as np

SEED = 1
H = 16
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extract_features(X_bytes):  # X_bytes: (n, 64) uint8
    n, d = X_bytes.shape
    assert d == 64
    x = X_bytes.astype(np.float32)  # work in byte space (0-255), linear transform of original signal
    feats = np.empty((n, 10), dtype=np.float32)

    mean = x.mean(axis=1)
    std = x.std(axis=1) + 1e-6
    xc = x - mean[:, None]

    feats[:, 0] = mean
    feats[:, 1] = std
    feats[:, 2] = x.min(axis=1)
    feats[:, 3] = x.max(axis=1)
    feats[:, 4] = np.abs(xc).max(axis=1)                    # max |dev from mean|
    diff1 = x[:, 1:] - x[:, :-1]
    feats[:, 5] = (diff1 * diff1).sum(axis=1)               # sum sq 1st diff
    diff2 = x[:, 2:] - 2 * x[:, 1:-1] + x[:, :-2]
    feats[:, 6] = (diff2 * diff2).sum(axis=1)               # sum sq 2nd diff
    # lag-1 autocorrelation
    num = (xc[:, 1:] * xc[:, :-1]).sum(axis=1)
    den = (xc * xc).sum(axis=1) + 1e-6
    feats[:, 7] = num / den
    # skewness
    feats[:, 8] = (xc ** 3).mean(axis=1) / (std ** 3)
    # excess kurtosis
    feats[:, 9] = (xc ** 4).mean(axis=1) / (std ** 4) - 3.0

    return feats


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Extract features
    F = extract_features(X_bytes)
    n, d = F.shape
    assert d == 10

    # Normalize features on training set
    feat_mean = F.mean(axis=0).astype(np.float32)
    feat_std = F.std(axis=0).astype(np.float32) + 1e-6
    Z = ((F - feat_mean) / feat_std).astype(np.float32)

    rng = np.random.default_rng(SEED)
    # Init MLP: 10 -> H -> 2
    W1 = (rng.uniform(-1, 1, (d, H)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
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
            # Forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            # Backward
            gh = g @ W2.T
            gh *= (a > 0)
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
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, d, H, C
    out = struct.pack("<4i", 0x414E4F46, d, H, C)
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
 * Input record: 64 bytes. Output record: 1 byte class (0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x414E4F46, d=10, H=16, C=2
 *   float32 feat_mean[10], feat_std[10]
 *   float32 W1[10*16], b1[16], W2[16*2], b2[2]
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4F46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 10 || H != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L
        + 4L * d * 2           // feat_mean, feat_std
        + 4L * d * H           // W1
        + 4L * H               // b1
        + 4L * H * C           // W2
        + 4L * C;              // b2
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *feat_mean = p; p += d;
    const float *feat_std  = p; p += d;
    const float *W1 = p; p += d * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += H * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float feat[10];
    float hidden[16];
    float logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Compute features on uint8 bytes (0-255)
        float sum = 0.0f, sum2 = 0.0f;
        float minv = 255.0f, maxv = 0.0f;
        for (int j = 0; j < 64; j++) {
            float v = (float)xi[j];
            sum += v;
            if (v < minv) minv = v;
            if (v > maxv) maxv = v;
        }
        float mean = sum / 64.0f;
        for (int j = 0; j < 64; j++) {
            float d = (float)xi[j] - mean;
            sum2 += d * d;
        }
        float variance = sum2 / 64.0f;
        float std = sqrtf(variance + 1e-6f);

        feat[0] = mean;
        feat[1] = std;
        feat[2] = minv;
        feat[3] = maxv;

        // max |dev from mean|
        float max_abs_dev = 0.0f;
        for (int j = 0; j < 64; j++) {
            float dev = fabsf((float)xi[j] - mean);
            if (dev > max_abs_dev) max_abs_dev = dev;
        }
        feat[4] = max_abs_dev;

        // sum sq 1st diff
        float sum_sq_diff1 = 0.0f;
        for (int j = 1; j < 64; j++) {
            float d = (float)xi[j] - (float)xi[j-1];
            sum_sq_diff1 += d * d;
        }
        feat[5] = sum_sq_diff1;

        // sum sq 2nd diff
        float sum_sq_diff2 = 0.0f;
        for (int j = 2; j < 64; j++) {
            float d = (float)xi[j] - 2.0f * (float)xi[j-1] + (float)xi[j-2];
            sum_sq_diff2 += d * d;
        }
        feat[6] = sum_sq_diff2;

        // lag-1 autocorrelation
        float num = 0.0f, den = 0.0f;
        for (int j = 1; j < 64; j++) {
            float d1 = (float)xi[j] - mean;
            float d0 = (float)xi[j-1] - mean;
            num += d1 * d0;
            den += d0 * d0;
        }
        feat[7] = (den > 1e-6f) ? num / den : 0.0f;

        // skewness
        float sum3 = 0.0f, sum4 = 0.0f;
        for (int j = 0; j < 64; j++) {
            float d = (float)xi[j] - mean;
            sum3 += d * d * d;
            sum4 += d * d * d * d;
        }
        float std3 = std * std * std;
        float std4 = std3 * std;
        feat[8] = (std3 > 1e-6f) ? sum3 / 64.0f / std3 : 0.0f;
        feat[9] = (std4 > 1e-6f) ? (sum4 / 64.0f / std4 - 3.0f) : -3.0f;

        // Normalize features
        for (int j = 0; j < d; j++) {
            feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        }

        // Hidden layer: ReLU(W1^T feat + b1)
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int j = 0; j < d; j++) {
                acc += feat[j] * W1[j * H + h];
            }
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) {
                acc += hidden[h] * W2[h * C + c];
            }
            logits[c] = acc;
        }

        // Argmax (first max wins)
        out_byte = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```