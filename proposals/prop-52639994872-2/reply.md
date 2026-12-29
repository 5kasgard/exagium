```hypothesis
label-specmlp: 25 handcrafted features (statistics, autocorrelation, FFT magnitudes, anomaly-specific) + 1-hidden-layer MLP (32 units). Features capture spikes, level shifts, frequency changes. Low inference cost: feature extraction ~2k ops, MLP ~1k ops. Fails if dev accuracy ≤ 0.986 or instructions > 10k/item.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
np.random.seed(SEED)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):
    n = X.shape[0]
    Xf = X.astype(np.float32)
    feats = np.zeros((n, 25), dtype=np.float32)
    for i in range(n):
        x = Xf[i]
        mean = x.mean()
        std = x.std()
        if std == 0:
            std = 1.0
        feats[i, 0] = mean
        feats[i, 1] = std
        feats[i, 2] = x.min()
        feats[i, 3] = x.max()
        feats[i, 4] = np.mean(np.abs(x - mean))
        for lag in range(1, 5):
            if lag < 64:
                feats[i, 4+lag] = np.corrcoef(x[:-lag], x[lag:])[0,1]
            else:
                feats[i, 4+lag] = 0
        fft = np.fft.rfft(x)
        mags = np.abs(fft[1:9])
        feats[i, 9:17] = mags
        feats[i, 17] = np.sum(np.abs(fft[9:])**2)
        zero_cross = np.sum((x[:-1] - mean) * (x[1:] - mean) < 0)
        feats[i, 18] = zero_cross
        feats[i, 19] = x.max() - x.min()
        feats[i, 20] = np.sum(x > mean + 2*std)
        feats[i, 21] = np.sum(x < mean - 2*std)
        feats[i, 22] = np.max(np.abs(np.diff(x)))
        feats[i, 23] = x[:32].mean() - x[32:].mean()
        t = np.arange(64, dtype=np.float32)
        slope = np.sum((t - t.mean()) * (x - mean)) / np.sum((t - t.mean())**2)
        feats[i, 24] = slope
    return feats

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    val_size = n // 5
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)
    
    feats = extract_features(X)
    feat_mean = feats[train_idx].mean(axis=0)
    feat_std = feats[train_idx].std(axis=0)
    feat_std[feat_std == 0] = 1.0
    feats_norm = (feats - feat_mean) / feat_std
    
    best_acc = -1
    best_params = None
    best_weights = None
    
    hidden_sizes = [16, 32, 64]
    lrs = [1e-3, 3e-3]
    l2s = [1e-4, 1e-5]
    
    for H in hidden_sizes:
        for lr in lrs:
            for l2 in l2s:
                n_feats = feats.shape[1]
                rng = np.random.default_rng(SEED)
                W1 = (rng.uniform(-1, 1, (n_feats, H)) * math.sqrt(6.0 / n_feats)).astype(np.float32)
                b1 = np.zeros(H, np.float32)
                W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
                b2 = np.zeros(C, np.float32)
                params = [W1, b1, W2, b2]
                state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
                t = 0
                BATCH = 64
                MAX_EPOCHS = 50
                for epoch in range(MAX_EPOCHS):
                    order = rng.permutation(len(train_idx))
                    for s in range(0, len(train_idx), BATCH):
                        idx = train_idx[order[s:s+BATCH]]
                        z = feats_norm[idx]
                        yy = y[idx]
                        h = z @ W1 + b1
                        h_relu = np.maximum(h, 0)
                        logits = h_relu @ W2 + b2
                        logits = logits - logits.max(axis=1, keepdims=True)
                        exp_logits = np.exp(logits)
                        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
                        grad_logits = probs
                        grad_logits[np.arange(len(yy)), yy] -= 1.0
                        grad_logits /= len(yy)
                        grad_W2 = h_relu.T @ grad_logits + l2 * W2
                        grad_b2 = grad_logits.sum(0)
                        grad_h_relu = grad_logits @ W2.T
                        grad_h = grad_h_relu * (h > 0)
                        grad_W1 = z.T @ grad_h + l2 * W1
                        grad_b1 = grad_h.sum(0)
                        grads = [grad_W1, grad_b1, grad_W2, grad_b2]
                        t += 1
                        for i, (p, gr) in enumerate(zip(params, grads)):
                            m, v = state[i]
                            m *= 0.9; m += 0.1 * gr
                            v *= 0.999; v += 0.001 * gr * gr
                            m_hat = m / (1 - 0.9 ** t)
                            v_hat = v / (1 - 0.999 ** t)
                            p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
                z_val = feats_norm[val_idx]
                h_val = np.maximum(z_val @ W1 + b1, 0)
                logits_val = h_val @ W2 + b2
                preds = logits_val.argmax(axis=1)
                acc = (preds == y[val_idx]).mean()
                if acc > best_acc:
                    best_acc = acc
                    best_params = (H, lr, l2)
                    best_weights = (W1.copy(), b1.copy(), W2.copy(), b2.copy())
    print(f"Best val acc: {best_acc:.4f}, params: {best_params}", file=sys.stderr)
    
    H, lr, l2 = best_params
    n_feats = feats.shape[1]
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (n_feats, H)) * math.sqrt(6.0 / n_feats)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    BATCH = 64
    MAX_EPOCHS = 100
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z = feats_norm[idx]
            yy = y[idx]
            h = z @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(len(yy)), yy] -= 1.0
            grad_logits /= len(yy)
            grad_W2 = h_relu.T @ grad_logits + l2 * W2
            grad_b2 = grad_logits.sum(0)
            grad_h_relu = grad_logits @ W2.T
            grad_h = grad_h_relu * (h > 0)
            grad_W1 = z.T @ grad_h + l2 * W1
            grad_b1 = grad_h.sum(0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    
    magic = 0x46454154
    n_feats = feats.shape[1]
    out = struct.pack("<4i", magic, n_feats, H, C)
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
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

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

static void compute_features(const unsigned char *x, float *feats) {
    float xf[64];
    for (int i = 0; i < 64; i++) xf[i] = (float)x[i];
    
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += xf[i];
    mean /= 64.0f;
    feats[0] = mean;
    
    float var = 0.0f;
    for (int i = 0; i < 64; i++) {
        float d = xf[i] - mean;
        var += d * d;
    }
    var /= 64.0f;
    float std = sqrtf(var);
    if (std == 0.0f) std = 1.0f;
    feats[1] = std;
    
    float minv = xf[0], maxv = xf[0];
    for (int i = 1; i < 64; i++) {
        if (xf[i] < minv) minv = xf[i];
        if (xf[i] > maxv) maxv = xf[i];
    }
    feats[2] = minv;
    feats[3] = maxv;
    
    float mad = 0.0f;
    for (int i = 0; i < 64; i++) mad += fabsf(xf[i] - mean);
    mad /= 64.0f;
    feats[4] = mad;
    
    for (int lag = 1; lag <= 4; lag++) {
        float num = 0.0f, den1 = 0.0f, den2 = 0.0f;
        for (int i = 0; i < 64 - lag; i++) {
            float d1 = xf[i] - mean;
            float d2 = xf[i+lag] - mean;
            num += d1 * d2;
            den1 += d1 * d1;
            den2 += d2 * d2;
        }
        float corr = 0.0f;
        if (den1 > 0 && den2 > 0) corr = num / sqrtf(den1 * den2);
        feats[4+lag] = corr;
    }
    
    for (int k = 1; k <= 8; k++) {
        float real = 0.0f, imag = 0.0f;
        for (int n = 0; n < 64; n++) {
            float angle = 2.0f * M_PI * k * n / 64.0f;
            real += xf[n] * cosf(angle);
            imag -= xf[n] * sinf(angle);
        }
        feats[8 + k] = sqrtf(real*real + imag*imag);
    }
    
    float high_power = 0.0f;
    for (int k = 9; k <= 32; k++) {
        float real = 0.0f, imag = 0.0f;
        for (int n = 0; n < 64; n++) {
            float angle = 2.0f * M_PI * k * n / 64.0f;
            real += xf[n] * cosf(angle);
            imag -= xf[n] * sinf(angle);
        }
        high_power += real*real + imag*imag;
    }
    feats[17] = high_power;
    
    int zero_cross = 0;
    for (int i = 0; i < 63; i++) {
        float d1 = xf[i] - mean;
        float d2 = xf[i+1] - mean;
        if (d1 * d2 < 0) zero_cross++;
    }
    feats[18] = (float)zero_cross;
    
    feats[19] = maxv - minv;
    
    int count_high = 0, count_low = 0;
    float thresh_high = mean + 2.0f * std;
    float thresh_low = mean - 2