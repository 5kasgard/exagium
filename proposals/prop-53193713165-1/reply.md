```hypothesis
Family: featmlp_anomaly (feature-based MLP for anomaly detection). Handcrafted time-series features (mean, std, min, max, range, first/second difference stats, autocorrelation lags 1-10) capture spike, level shift, and frequency change anomalies. A small MLP (21->16 ReLU->2) adds nonlinearity. Expect to beat label-linear (0.9695) and approach 0.98+ with low CPU cost (~5k instructions). Failure would be dev accuracy <0.97 or inference crashes due to feature mismatch.
```
```python
import json, math, struct, sys
import numpy as np

def compute_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    Xf = X.astype(np.float32)
    feats = np.zeros((n, 21), dtype=np.float32)
    # 0: mean
    feats[:,0] = Xf.mean(axis=1)
    # 1: std (population)
    feats[:,1] = Xf.std(axis=1, ddof=0)
    # 2: min
    feats[:,2] = Xf.min(axis=1)
    # 3: max
    feats[:,3] = Xf.max(axis=1)
    # 4: range
    feats[:,4] = feats[:,3] - feats[:,2]
    # first differences
    d1 = np.diff(Xf, axis=1)  # (n, 63)
    feats[:,5] = d1.mean(axis=1)
    feats[:,6] = d1.std(axis=1, ddof=0)
    feats[:,7] = d1.max(axis=1)
    feats[:,8] = d1.min(axis=1)
    # second differences
    d2 = np.diff(d1, axis=1)  # (n, 62)
    feats[:,9] = d2.mean(axis=1)
    feats[:,10] = d2.std(axis=1, ddof=0)
    # autocorrelation lags 1..10
    mean = feats[:,0:1]
    var = feats[:,1:2] ** 2
    for lag in range(1, 11):
        x1 = Xf[:, :64-lag]
        x2 = Xf[:, lag:]
        corr = ((x1 - mean) * (x2 - mean)).sum(axis=1) / (var.flatten() * (64 - lag))
        feats[:, 10+lag] = corr
    return feats

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64
    C = card["classes"]
    feats = compute_features(X_bytes)
    nfeat = feats.shape[1]  # 21
    # normalize features
    f_mean = feats.mean(axis=0).astype(np.float32)
    f_std = feats.std(axis=0, ddof=0).astype(np.float32)
    f_std[f_std == 0] = 1.0
    feats_norm = (feats - f_mean) / f_std
    # model
    H = 16
    rng = np.random.default_rng(1)
    # He initialization for ReLU
    W1 = (rng.normal(0, math.sqrt(2.0/nfeat), (nfeat, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0/H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    # hyperparameters
    LR = 3e-3
    L2 = 1e-4
    BATCH = 64
    SAMPLES = 600000
    MAX_EPOCHS = 100
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = feats_norm[idx]
            yy = y[idx]
            # forward
            h = x @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            # softmax cross-entropy gradient
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(len(yy)), yy] -= 1.0
            grad_logits /= len(yy)
            # backward
            grad_W2 = h_relu.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_h_relu = grad_logits @ W2.T
            grad_h = grad_h_relu * (h > 0)
            grad_W1 = x.T @ grad_h + L2 * W1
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
    # export weights
    magic = 0x464D4C31  # FML1
    out = struct.pack('<4i', magic, nfeat, H, C)
    out += f_mean.astype('<f4').tobytes()
    out += f_std.astype('<f4').tobytes()
    out += W1.astype('<f4').tobytes()
    out += b1.astype('<f4').tobytes()
    out += W2.astype('<f4').tobytes()
    out += b2.astype('<f4').tobytes()
    open(sys.argv[4], 'wb').write(out)

if __name__ == '__main__':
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

static void compute_features(const unsigned char *x, float *feat) {
    float f[64];
    for (int i = 0; i < 64; i++) f[i] = (float)x[i];
    // mean
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += f[i];
    mean /= 64.0f;
    feat[0] = mean;
    // std (population)
    float var