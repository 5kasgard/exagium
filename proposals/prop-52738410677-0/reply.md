```hypothesis
Family: label-anomfeat (engineered features + small MLP for anomaly detection).
Why: The anomaly types (spike, level shift, frequency change) manifest as distinct temporal patterns
     that per-position linear models cannot correlate. Engineered features (differences, window stats,
     autocorrelation) capture these invariantly to sinusoid phase/frequency. A 32-unit ReLU MLP on
     32 float32 features should exceed linear accuracy with ~1500 ops/item (still very fast).
Failure: If dev accuracy <= label-linear, or inference cost > 2x label-linear, the approach fails.
```
```python
"""label-anomfeat: engineered features + 1-hidden-layer MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only. Exports feature norm + MLP weights."""
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen a priori for this task family)
H = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # 'ANOM' little-endian
F = 32  # number of engineered features
C = 2   # classes (fixed by task)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(bytes64):
    """64 uint8 -> 64 float32 in [-4, 4]."""
    # (b/255)*8 - 4 = (b - 127.5) * (8/255)
    return ((bytes64.astype(np.float32) - 127.5) * (8.0 / 255.0))


def extract_features(x):
    """x: (64,) float32 -> (F,) float32 features."""
    f = np.empty(F, dtype=np.float32)
    # Global stats
    f[0] = x.mean()
    f[1] = x.std()
    f[2] = x.max()
    f[3] = x.min()
    f[4] = f[2] - f[3]  # range
    # Median and IQR via partial sort (approximate)
    xs = np.sort(x)
    f[5] = xs[32]  # median
    f[6] = xs[48] - xs[16]  # IQR approx

    # First differences (63)
    d1 = x[1:] - x[:-1]
    f[7] = d1.mean()
    f[8] = d1.std()
    f[9] = d1.max()
    f[10] = d1.min()
    f[11] = np.abs(d1).max()
    f[12] = np.abs(d1).mean()

    # Second differences (62)
    d2 = d1[1:] - d1[:-1]
    f[13] = d2.mean()
    f[14] = d2.std()
    f[15] = d2.max()
    f[16] = d2.min()
    f[17] = np.abs(d2).max()
    f[18] = np.abs(d2).mean()

    # Third differences (61) - spike sensitivity
    d3 = d2[1:] - d2[:-1]
    f[19] = np.abs(d3).max()
    f[20] = np.abs(d3).mean()

    # Quarter-window stats (16 samples each)
    for q in range(4):
        seg = x[q*16:(q+1)*16]
        f[21 + q*2] = seg.mean()
        f[22 + q*2] = seg.std()

    # Zero-crossing rate of demeaned signal
    xc = x - f[0]
    f[29] = np.sum((xc[:-1] * xc[1:]) < 0).astype(np.float32) / 63.0

    # Autocorrelation at lags 1, 2
    xnorm = xc / (np.sqrt(np.sum(xc*xc)) + 1e-8)
    f[30] = np.sum(xnorm[:-1] * xnorm[1:])   # lag 1
    f[31] = np.sum(xnorm[:-2] * xnorm[2:])   # lag 2

    return f


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64 and card["classes"] == 2

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Extract features for all samples
    X_feat = np.empty((n, F), dtype=np.float32)
    for i in range(n):
        x = dequantize(X_bytes[i])
        X_feat[i] = extract_features(x)

    # Feature normalization (on all training data)
    feat_mean = X_feat.mean(axis=0).astype(np.float32)
    feat_std = X_feat.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z = (X_feat - feat_mean) / feat_std  # (n, F) float32

    # MLP init
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p, dtype=np.float32), np.zeros_like(p, dtype=np.float32)) for p in params]

    # Training loop (Adam)
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Forward
            a = z @ W1 + b1
            h = np.maximum(a, 0, dtype=np.float32)
            logits = h @ W2 + b2
            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)  # (B, C)
            # Backprop
            gh = g @ W2.T * (a > 0)  # (B, H)
            grads = [
                z.T @ gh + L2 * W1,   # W1
                gh.sum(axis=0),        # b1
                h.T @ g + L2 * W2,    # W2
                g.sum(axis=0),         # b2
            ]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    W1, b1, W2, b2 = params

    # Export weights.bin
    # Header: magic, F, H, C (4 int32)
    # feature_mean[F], feature_std[F] (float32)
    # W1[F*H], b1[H], W2[H*C], b2[C] (float32)
    header = struct.pack("<4i", MAGIC, F, H, C)
    body = (
        feat_mean.tobytes() +
        feat_std.tobytes() +
        W1.tobytes() +
        b1.tobytes() +
        W2.tobytes() +
        b2.tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-anomfeat inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1) per record. */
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

/* Dequantize and compute 32 features into feat[32] (float). */
static void compute_features(const unsigned char *bytes64, float *feat) {
    float x[64];
    for (int i = 0; i < 64; i++) {
        x[i] = (bytes64[i] - 127.5f) * (8.0f / 255.0f);
    }

    // Global stats
    float sum = 0, sum2 = 0, maxv = -1e9, minv = 1e9;
    for (int i = 0; i < 64; i++) {
        float v = x[i];
        sum += v; sum2 += v*v;
        if (v > maxv) maxv = v;
        if (v < minv) minv = v;
    }
    float mean = sum / 64.0f;
    float std = sqrtf(fmaxf(0.0f, sum2/64.0f - mean*mean));
    feat[0] = mean;
    feat[1] = std;
    feat[2] = maxv;
    feat[3] = minv;
    feat[4] = maxv - minv;

    // Median and IQR via sort (small, fixed size)
    float xs[64];
    memcpy(xs, x, sizeof(xs));
    for (int i = 1; i < 64; i++) {
        float key = xs[i]; int j = i - 1;
        while (j >= 0 && xs[j] > key) { xs[j+1] = xs[j]; j--; }
        xs[j+1] = key;
    }
    feat[5] = xs[32];
    feat[6] = xs[48] - xs[16];

    // First differences
    float d1[63];
    for (int i = 0; i < 63; i++) d1[i] = x[i+1] - x[i];
    sum = 0; sum2 = 0; maxv = -1e9; minv = 1e9; float maxabs = 0, meanabs = 0;
    for (int i = 0; i < 63; i++) {
        float v = d1[i];
        sum += v; sum2 += v*v;
        if (v > maxv) maxv = v;
        if (v < minv) minv = v;
        float av = fabsf(v);
        if (av > maxabs) maxabs = av;
        meanabs += av;
    }
    feat[7] = sum / 63.0f;
    feat[8] = sqrtf(fmaxf(0.0f, sum2/63.0f - feat[7]*feat[7]));
    feat[9] = maxv;
    feat[10] = minv;
    feat[11] = maxabs;
    feat[12] = meanabs / 63.0f;

    // Second differences
    float d2[62];
    for (int i = 0; i < 62; i++) d2[i] = d1[i+1] - d1[i];
    sum = 0; sum2 = 0; maxv = -1e9; minv = 1e9; maxabs = 0; meanabs = 0;
    for (int i = 0; i < 62; i++) {
        float v = d2[i];
        sum += v; sum2 += v*v;
        if (v > maxv) maxv = v;
        if (v < minv) minv = v;
        float av = fabsf(v);
        if (av > maxabs) maxabs = av;
        meanabs += av;
    }
    feat[13] = sum / 62.0f;
    feat[14] = sqrtf(fmaxf(0.0f, sum2/62.0f - feat[13]*feat[13]));
    feat[15] = maxv;
    feat[16] = minv;
    feat[17] = maxabs;
    feat[18] = meanabs / 62.0f;

    // Third differences
    float d3[61];
    for (int i = 0; i < 61; i++) d3[i] = d2[i+1] - d2[i];
    maxabs = 0; meanabs = 0;
    for (int i = 0; i < 61; i++) {
        float av = fabsf(d3[i]);
        if (av > maxabs) maxabs = av;
        meanabs += av;
    }
    feat[19] = maxabs;
    feat[20] = meanabs / 61.0f;

    // Quarter-window stats (16 each)
    for (int q = 0; q < 4; q++) {
        sum = 0; sum2 = 0;
        for (int i = 0; i < 16; i++) {
            float v = x[q*16 + i];
            sum += v; sum2 += v*v;
        }
        float m = sum / 16.0f;
        feat[21 + q*2] = m;
        feat[22 + q*2] = sqrtf(fmaxf(0.0f, sum2/16.0f - m*m));
    }

    // Zero-crossing rate of demeaned
    int zc = 0;
    float prev = x[0] - mean;
    for (int i = 1; i < 64; i++) {
        float cur = x[i] - mean;
        if (prev * cur < 0) zc++;
        prev = cur;
    }
    feat[29] = zc / 63.0f;

    // Autocorrelation lags 1, 2
    float norm = 0;
    for (int i = 0; i < 64; i++) {
        float v = x[i] - mean;
        norm += v*v;
    }
    norm = sqrtf(norm) + 1e-8f;
    float ac1 = 0, ac2 = 0;
    for (int i = 0; i < 63; i++) {
        ac1 += (x[i] - mean) * (x[i+1] - mean);
    }
    for (int i = 0; i < 62; i++) {
        ac2 += (x[i] - mean) * (x[i+2] - mean);
    }
    feat[30] = ac1 / (norm * norm);
    feat[31] = ac2 / (norm * norm);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;

    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 32 || H != 32 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }

    long expected = 16L + 4L*(F + F + F*H + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std  = feat_mean + F;
    const float *W1 = feat_std + F;
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[32], z[32], hidden[32], logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        compute_features(xi, feat);

        // Normalize
        for (int j = 0; j < F; j++) z[j] = (feat[j] - feat_mean[j]) / feat_std[j];

        // Hidden layer: ReLU(W1^T z + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < F; j++) sum += z[j] * W1[(long)j * H + h];
            hidden[h] = sum > 0 ? sum : 0;
        }

        // Output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        out_byte = best;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```