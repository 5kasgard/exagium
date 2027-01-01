```hypothesis
Family: anomfeat_mlp (handcrafted features + small MLP). The anomaly task involves structured sinusoidal signals where simple statistics (autocorrelation, spectral magnitudes, spike/level-shift detectors) capture the injected anomalies better than per-byte linear models. A 28-feature extractor fed into a 32-unit ReLU MLP should exceed label-linear's 0.9695 accuracy while remaining fast (≈5k instructions/item). Failure would be dev accuracy ≤0.97 or inference cost >10k instructions.
```

```python
import json, math, struct, sys
import numpy as np

HIDDEN = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x414E4F4D  # 'ANOM'
VERSION = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(x_bytes):
    """x_bytes: 64 uint8 values. Returns float32 feature vector of length 28."""
    x = (np.array(x_bytes, dtype=np.float32) / 255.0) * 8.0 - 4.0  # back to [-4,4]
    n = len(x)
    feats = []
    # 0-5: basic stats
    feats.append(x.mean())
    feats.append(x.std())
    feats.append(x.min())
    feats.append(x.max())
    feats.append(np.median(x))
    feats.append(x.max() - x.min())
    # 6-15: autocorrelation lags 1..10
    xc = x - x.mean()
    denom = np.dot(xc, xc) + 1e-8
    for lag in range(1, 11):
        feats.append(np.dot(xc[:-lag], xc[lag:]) / denom)
    # 16-23: DFT magnitudes at k=1..8
    for k in range(1, 9):
        angles = 2 * np.pi * k * np.arange(n) / n
        real = np.dot(x, np.cos(angles))
        imag = np.dot(x, np.sin(angles))
        feats.append(math.hypot(real, imag))
    # 24: total variation (sum of squared differences)
    feats.append(np.sum(np.diff(x) ** 2))
    # 25: max abs deviation from moving median (window 5)
    max_dev = 0.0
    for i in range(2, n - 2):
        window = x[i-2:i+3]
        med = np.median(window)
        dev = abs(x[i] - med)
        if dev > max_dev:
            max_dev = dev
    feats.append(max_dev)
    # 26: mean difference between first and second half
    feats.append(x[:32].mean() - x[32:].mean())
    # 27: zero-crossing rate of demeaned signal
    xc = x - x.mean()
    zc = np.sum((xc[:-1] * xc[1:]) < 0) / (n - 1)
    feats.append(zc)
    return np.array(feats, dtype=np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    train_recs = records(sys.argv[2])
    key_recs = records(sys.argv[3])
    X_bytes = np.array([list(r) for r in train_recs], dtype=np.uint8)
    y = np.array([r[0] for r in key_recs], dtype=np.int64)
    C = card["classes"]
    n = X_bytes.shape[0]

    # Extract features
    print("Extracting features...", file=sys.stderr)
    feats_list = [extract_features(X_bytes[i]) for i in range(n)]
    F = np.stack(feats_list)  # (n, 28)
    # Normalize features
    f_mean = F.mean(axis=0).astype(np.float32)
    f_std = F.std(axis=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    Z = ((F - f_mean) / f_std).astype(np.float32)

    # Initialize MLP
    rng = np.random.default_rng(SEED)
    D = Z.shape[1]
    W1 = (rng.uniform(-1, 1, (D, HIDDEN)) * math.sqrt(6.0 / D)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            # softmax gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            # backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = g @ W2.T
            gh[a <= 0] = 0  # ReLU mask
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(0)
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
    out = struct.pack("<4i", MAGIC, VERSION, D, HIDDEN, C)
    out += f_mean.tobytes() + f_std.tobytes()
    out += W1.tobytes() + b1.tobytes() + W2.tobytes() + b2.tobytes()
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
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

/* Sort 5 floats (for moving median) */
static float median5(float a[5]) {
    for (int i = 1; i < 5; i++) {
        float key = a[i];
        int j = i - 1;
        while (j >= 0 && a[j] > key) { a[j+1] = a[j]; j--; }
        a[j+1] = key;
    }
    return a[2];
}

/* Median of 64 floats via simple insertion sort */
static float median64(float *x, int n) {
    for (int i = 1; i < n; i++) {
        float key = x[i];
        int j = i - 1;
        while (j >= 0 && x[j] > key) { x[j+1] = x[j]; j--; }
        x[j+1] = key;
    }
    return x[n/2];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x414E4F4D || hd[1] != 1) { fprintf(stderr, "bad weights magic/version\n"); return 3; }
    int D = hd[2], H = hd[3], C = hd[4];
    if (C != 2 || D <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 20 + (size_t)D * 4 * 2 + (size_t)D * H * 4 + H * 4 + (size_t)H * C * 4 + C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *f_mean = (const float *)(hd + 5);
    const float *f_std  = f_mean + D;
    const float *W1 = f_std + D;
    const float *b1 = W1 + (size_t)D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (size_t)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *features = malloc(D * sizeof(float));
    float *hidden = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float tmp64[64], window[5];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* convert to float in [-4,4] */
        for (int j = 0; j < 64; j++) tmp64[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        /* 0: mean */
        float sum = 0; for (int j = 0; j < 64; j++) sum += tmp64[j];
        float mean = sum / 64.0f;
        features[0] = mean;

        /* 1: std */
        float var = 0; for (int j = 0; j < 64; j++) { float d = tmp64[j] - mean; var += d*d; }
        features[1] = sqrtf(var / 64.0f);

        /* 2: min, 3: max */
        float mn = tmp64[0], mx = tmp64[0];
        for (int j = 1; j < 64; j++) { if (tmp64[j] < mn) mn = tmp64[j]; if (tmp64[j] > mx) mx = tmp64[j]; }
        features[2] = mn; features[3] = mx;

        /* 4: median */
        memcpy(features + 4, tmp64, 64 * sizeof(float)); // reuse features[4..67] as temp? better use separate array
        // We'll use a separate array for median to avoid overwriting features
        float tmp_median[64];
        memcpy(tmp_median, tmp64, 64 * sizeof(float));
        features[4] = median64(tmp_median, 64);

        /* 5: range */
        features[5] = mx - mn;

        /* 6-15: autocorrelation lags 1..10 */
        float denom = var + 1e-8f;
        for (int lag = 1; lag <= 10; lag++) {
            float num = 0;
            for (int j = 0; j < 64 - lag; j++) num += (tmp64[j] - mean) * (tmp64[j+lag] - mean);
            features[5 + lag] = num / denom;
        }

        /* 16-23: DFT magnitudes k=1..8 */
        for (int kk = 1; kk <= 8; kk++) {
            float real = 0, imag = 0;
            for (int j = 0; j < 64; j++) {
                float angle = 2 * M_PI * kk * j / 64.0f;
                real += tmp64[j] * cosf(angle);
                imag += tmp64[j] * sinf(angle);
            }
            features[15 + kk] = sqrtf(real*real + imag*imag);
        }

        /* 24: total variation */
        float tv = 0;
        for (int j = 1; j < 64; j++) { float d = tmp64[j] - tmp64[j-1]; tv += d*d; }
        features[24] = tv;

        /* 25: max abs deviation from moving median (window 5) */
        float max_dev = 0;
        for (int j = 2; j < 62; j++) {
            for (int w = 0; w < 5; w++) window[w] = tmp64[j-2+w];
            float med = median5(window);
            float dev = fabsf(tmp64[j] - med);
            if (dev > max_dev) max_dev = dev;
        }
        features[25] = max_dev;

        /* 26: mean diff first vs second half */
        float sum1 = 0, sum2 = 0;
        for (int j = 0; j < 32; j++) sum1 += tmp64[j];
        for (int j = 32; j < 64; j++) sum2 += tmp64[j];
        features[26] = sum1/32.0f - sum2/32.0f;

        /* 27: zero-crossing rate */
        int zc = 0;
        for (int j = 0; j < 63; j++) {
            float a = tmp64[j] - mean;
            float b = tmp64[j+1] - mean;
            if (a * b < 0) zc++;
        }
        features[27] = zc / 63.0f;

        /* Normalize features */
        for (int f = 0; f < D; f++) {
            features[f] = (features[f] - f_mean[f]) / f_std[f];
        }

        /* Forward pass: hidden layer */
        for (int h = 0; h < H; h++) {
            float acc = b1[h];
            for (int f = 0; f < D; f++) acc += features[f] * W1[(size_t)f * H + h];
            hidden[h] = acc > 0 ? acc : 0;
        }
        /* Output layer */
        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < H; h++) acc += hidden[h] * W2[(size_t)h * C + c];
            logits[c] = acc;
        }
        /* Argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```