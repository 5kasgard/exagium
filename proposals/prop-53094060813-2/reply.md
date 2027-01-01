```hypothesis
Family: anomfeat-mlp (handcrafted features + tiny MLP). The 64-sample quantized sinusoids have anomalies (spike, level shift, frequency change) that are easily captured by a few statistical features (mean, std, autocorrelation, zero-crossings, max deviation, etc.). A small MLP (10 features -> 16 ReLU -> 2 classes) is extremely cheap at inference (≈1k instructions) and should beat the linear baseline (0.9695) by a wide margin, approaching the 0.98+ of specialized convolutional models. If dev accuracy is below 0.975, the feature set is insufficient.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters (chosen on tuning split)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
H = 16          # hidden units
F = 10          # number of handcrafted features
C = 2           # classes
MAGIC = 0x414E4F4D  # "ANOM"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    # (x+4)/8*255 rounded and clipped to 0..255  ->  x = byte/255*8 - 4
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0

def extract_features(x):  # x: (64,) float32
    feats = np.zeros(F, dtype=np.float32)
    # 0: mean
    feats[0] = x.mean()
    # 1: std
    feats[1] = x.std()
    # 2: max absolute deviation from mean
    feats[2] = np.max(np.abs(x - feats[0]))
    # 3: autocorrelation lag 1
    if feats[1] > 1e-6:
        feats[3] = np.corrcoef(x[:-1], x[1:])[0,1]
    else:
        feats[3] = 0.0
    # 4: autocorrelation lag 2
    if feats[1] > 1e-6 and len(x) > 2:
        feats[4] = np.corrcoef(x[:-2], x[2:])[0,1]
    else:
        feats[4] = 0.0
    # 5: zero-crossing rate
    signs = np.sign(x)
    feats[5] = np.sum(signs[1:] != signs[:-1]) / 63.0
    # 6: energy (mean square)
    feats[6] = np.mean(x * x)
    # 7: min
    feats[7] = np.min(x)
    # 8: max
    feats[8] = np.max(x)
    # 9: max absolute consecutive difference
    feats[9] = np.max(np.abs(x[1:] - x[:-1]))
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64
    assert card["classes"] == 2

    # Load data
    train_in = records(sys.argv[2])
    train_key = records(sys.argv[3])
    n = len(train_in)
    X_bytes = np.frombuffer(b"".join(train_in), dtype=np.uint8).reshape(n, 64)
    y = np.array([r[0] for r in train_key], dtype=np.int64)

    # Extract features
    X_feat = np.zeros((n, F), dtype=np.float32)
    for i in range(n):
        x = dequantize(X_bytes[i])
        X_feat[i] = extract_features(x)

    # Initialize MLP
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Adam training
    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = X_feat[idx], y[idx]
            # Forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # Softmax gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # Backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(axis=0)
            gh = g @ W2.T
            gh[a <= 0] = 0.0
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

    # Save weights
    # Header: magic, F, H, C (4 int32)
    header = struct.pack("<4i", MAGIC, F, H, C)
    # Parameters in order: W1, b1, W2, b2 (all float32 little-endian)
    body = b""
    for p in params:
        body += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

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
    if (nw < 16 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (C != 2 || F != 10 || H != 16) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4L * ((long)F * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W1 = (const float *)(hd + 4);
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(F * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Dequantize and compute features
        float xs[64];
        for (int j = 0; j < 64; j++) {
            xs[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;
        }
        // 0: mean
        float mean = 0.0f;
        for (int j = 0; j < 64; j++) mean += xs[j];
        mean /= 64.0f;
        feat[0] = mean;
        // 1: std
        float var = 0.0f;
        for (int j = 0; j < 64; j++) { float d = xs[j] - mean; var += d * d; }
        var /= 64.0f;
        float std = sqrtf(var);
        feat[1] = std;
        // 2: max absolute deviation
        float max_dev = 0.0f;
        for (int j = 0; j < 64; j++) {
            float d = fabsf(xs[j] - mean);
            if (d > max_dev) max_dev = d;
        }
        feat[2] = max_dev;
        // 3: autocorr lag 1
        if (std > 1e-6f) {
            float cov = 0.0f;
            for (int j = 0; j < 63; j++) cov += (xs[j] - mean) * (xs[j+1] - mean);
            cov /= 63.0f;
            feat[3] = cov / (std * std);
        } else feat[3] = 0.0f;
        // 4: autocorr lag 2
        if (std > 1e-6f) {
            float cov = 0.0f;
            for (int j = 0; j < 62; j++) cov += (xs[j] - mean) * (xs[j+2] - mean);
            cov /= 62.0f;
            feat[4] = cov / (std * std);
        } else feat[4] = 0.0f;
        // 5: zero-crossing rate
        int zc = 0;
        for (int j = 1; j < 64; j++) {
            if ((xs[j] >= 0) != (xs[j-1] >= 0)) zc++;
        }
        feat[5] = zc / 63.0f;
        // 6: energy (mean square)
        float energy = 0.0f;
        for (int j = 0; j < 64; j++) energy += xs[j] * xs[j];
        feat[6] = energy / 64.0f;
        // 7: min
        float mn = xs[0];
        for (int j = 1; j < 64; j++) if (xs[j] < mn) mn = xs[j];
        feat[7] = mn;
        // 8: max
        float mx = xs[0];
        for (int j = 1; j < 64; j++) if (xs[j] > mx) mx = xs[j];
        feat[8] = mx;
        // 9: max absolute consecutive diff
        float max_diff = 0.0f;
        for (int j = 1; j < 64; j++) {
            float d = fabsf(xs[j] - xs[j-1]);
            if (d > max_diff) max_diff = d;
        }
        feat[9] = max_diff;

        // Forward pass: hidden = ReLU(feat * W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int f = 0; f < F; f++) sum += feat[f] * W1[(long)f * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // logits = hidden * W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```