```hypothesis
Family: label-anomfeat (feature-based MLP for anomaly detection). 
Why: The anomalies (spike, level shift, frequency change) manifest in statistical features of the 64-sample window. A small MLP on 10 handcrafted features (mean, std, range, max/mean diff, autocorr lags 1-2, linear slope, skewness, kurtosis) captures these patterns better than a linear model on raw bytes, while remaining extremely fast at inference (only ~10*8 + 8*2 = 112 multiply-adds per item). 
Failure: If dev accuracy does not exceed label-linear by at least 0.5% (absolute) or if inference cost exceeds label-linear by more than 2x.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (same as label-linear for consistency)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
H = 8  # hidden units

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(window):
    """window: bytes of length 64, returns list of 10 floats"""
    x = np.frombuffer(window, dtype=np.uint8).astype(np.float64)
    n = len(x)
    # 1. mean
    mean = x.mean()
    # 2. std
    std = x.std()
    if std == 0:
        std = 1.0
    # 3. range
    r = x.max() - x.min()
    # 4. max absolute diff
    diff = np.abs(np.diff(x))
    max_diff = diff.max()
    # 5. mean absolute diff
    mean_diff = diff.mean()
    # 6. autocorr lag 1
    xc = x - mean
    denom = np.sum(xc * xc)
    if denom == 0:
        ac1 = 0.0
    else:
        ac1 = np.sum(xc[:-1] * xc[1:]) / denom
    # 7. autocorr lag 2
    if denom == 0:
        ac2 = 0.0
    else:
        ac2 = np.sum(xc[:-2] * xc[2:]) / denom
    # 8. linear regression slope
    t = np.arange(n, dtype=np.float64)
    t_mean = t.mean()
    slope = np.sum((t - t_mean) * xc) / np.sum((t - t_mean) ** 2)
    # 9. skewness
    skew = np.mean((xc / std) ** 3)
    # 10. kurtosis (excess)
    kurt = np.mean((xc / std) ** 4) - 3.0
    return [mean, std, r, max_diff, mean_diff, ac1, ac2, slope, skew, kurt]

def main():
    card = json.load(open(sys.argv[1]))
    train_in = sys.argv[2]
    train_key = sys.argv[3]
    weights_path = sys.argv[4]

    X_bytes = records(train_in)
    y = np.array([r[0] for r in records(train_key)], dtype=np.int64)
    C = card["classes"]
    n = len(X_bytes)
    d = card["input"]["bytes"]  # should be 64

    # Compute features for all windows
    F = 10
    features = np.zeros((n, F), dtype=np.float64)
    for i, win in enumerate(X_bytes):
        features[i] = compute_features(win)

    # Standardize features (per feature)
    feat_mean = features.mean(axis=0)
    feat_std = features.std(axis=0)
    feat_std[feat_std == 0] = 1.0
    Z = (features - feat_mean) / feat_std
    Z = Z.astype(np.float32)

    # Train MLP with one hidden layer (H units, ReLU)
    rng = np.random.default_rng(SEED)
    # He initialization
    W1 = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, y_idx):
        # logits: (batch, C)
        # y_idx: (batch,)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return (probs / len(y_idx)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # forward
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yy)
            # backward
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = (g @ W2.T) * (a > 0)
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # Magic: 0x414E4F4D ('ANOM')
    magic = 0x414E4F4D
    out = struct.pack("<4i", magic, F, H, C)
    out += feat_mean.astype("<f4").tobytes()
    out += feat_std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(weights_path, "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Feature-based MLP for anomaly detection: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1). */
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

static void compute_features(const unsigned char *win, float *feat) {
    double x[64];
    for (int i = 0; i < 64; i++) x[i] = win[i];
    double mean = 0.0;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0;
    double std = 0.0;
    for (int i = 0; i < 64; i++) { double d = x[i] - mean; std += d * d; }
    std = sqrt(std / 64.0);
    if (std == 0.0) std = 1.0;
    double min = x[0], max = x[0];
    for (int i = 1; i < 64; i++) {
        if (x[i] < min) min = x[i];
        if (x[i] > max) max = x[i];
    }
    double range = max - min;
    double max_diff = 0.0, sum_diff = 0.0;
    for (int i = 0; i < 63; i++) {
        double d = fabs(x[i+1] - x[i]);
        if (d > max_diff) max_diff = d;
        sum_diff += d;
    }
    double mean_diff = sum_diff / 63.0;
    double xc[64];
    for (int i = 0; i < 64; i++) xc[i] = x[i] - mean;
    double denom = 0.0;
    for (int i = 0; i < 64; i++) denom += xc[i] * xc[i];
    double ac1 = 0.0, ac2 = 0.0;
    if (denom != 0.0) {
        double num1 = 0.0, num2 = 0.0;
        for (int i = 0; i < 63; i++) num1 += xc[i] * xc[i+1];
        for (int i = 0; i < 62; i++) num2 += xc[i] * xc[i+2];
        ac1 = num1 / denom;
        ac2 = num2 / denom;
    }
    double slope = 0.0;
    double t_mean = 31.5; // (0+63)/2
    double t_denom = 0.0;
    for (int i = 0; i < 64; i++) {
        double ti = i - t_mean;
        slope += ti * xc[i];
        t_denom += ti * ti;
    }
    if (t_denom != 0.0) slope /= t_denom;
    double skew = 0.0, kurt = 0.0;
    if (std != 0.0) {
        for (int i = 0; i < 64; i++) {
            double z = xc[i] / std;
            double z3 = z * z * z;
            double z4 = z3 * z;
            skew += z3;
            kurt += z4;
        }
        skew /= 64.0;
        kurt = kurt / 64.0 - 3.0;
    }
    feat[0] = (float)mean;
    feat[1] = (float)std;
    feat[2] = (float)range;
    feat[3] = (float)max_diff;
    feat[4] = (float)mean_diff;
    feat[5] = (float)ac1;
    feat[6] = (float)ac2;
    feat[7] = (float)slope;
    feat[8] = (float)skew;
    feat[9] = (float)kurt;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F != 10 || H != 8 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    // Expected size: 16 (header) + F*4 (mean) + F*4 (std) + F*H*4 (W1) + H*4 (b1) + H*C*4 (W2) + C*4 (b2)
    long expected = 16 + 4L * (F + F + F*H + H + H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std = feat_mean + F;
    const float *W1 = feat_std + F;
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10];
    float hidden[8];
    float logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        // Standardize
        for (int f = 0; f < F; f++) {
            feat[f] = (feat[f] - feat_mean[f]) / feat_std[f];
        }
        // Hidden layer: ReLU(feat * W1 + b1)
        for (int h = 0; h < H; h++) {
            double sum = b1[h];
            for (int f = 0; f < F; f++) sum += feat[f] * W1[(long)f * H + h];
            hidden[h] = (float)(sum > 0.0 ? sum : 0.0);
        }
        // Output layer
        for (int c = 0; c < C; c++) {
            double sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = (float)sum;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```