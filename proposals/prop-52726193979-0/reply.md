```hypothesis
Family: anomlp (anomaly MLP on handcrafted features). The 64-byte windows are quantized noisy sinusoids; anomalies are spikes, level shifts, or frequency changes. A small set of time-domain features (mean, std, max diffs, zero-crossings, autocorrelations) captures these distortions better than raw bytes. A tiny MLP (10→16→2) on these features should exceed linear accuracy with minimal inference cost. If dev accuracy ≤ label-linear (~0.9695) or cost > 2× label-linear, the hypothesis fails.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR_GRID = [0.001, 0.003]
H_GRID = [8, 16, 32]
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
TUNE_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(x_bytes):
    # x_bytes: (64,) uint8
    x = x_bytes.astype(np.float32)
    n = len(x)
    mean = np.mean(x)
    std = np.std(x)
    diff1 = np.abs(np.diff(x))
    max_diff1 = np.max(diff1) if n > 1 else 0.0
    diff2 = np.abs(np.diff(x, n=2))
    max_diff2 = np.max(diff2) if n > 2 else 0.0
    x_demean = x - mean
    zero_cross = np.sum((x_demean[:-1] * x_demean[1:]) < 0)
    zc_rate = zero_cross / (n - 1) if n > 1 else 0.0
    if std > 0:
        acf1 = np.mean(x_demean[:-1] * x_demean[1:]) / (std * std)
        acf2 = np.mean(x_demean[:-2] * x_demean[2:]) / (std * std)
        acf3 = np.mean(x_demean[:-3] * x_demean[3:]) / (std * std)
    else:
        acf1 = acf2 = acf3 = 0.0
    max_val = np.max(x)
    min_val = np.min(x)
    range_val = max_val - min_val
    feats = np.array([mean, std, max_diff1, max_diff2, zero_cross, acf1, acf2, acf3, zc_rate, range_val], dtype=np.float32)
    return feats

def softmax_cross_entropy_grad(logits, y):
    # logits: (B, C), y: (B,)
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B

def forward(W1, b1, W2, b2, X, H):
    # X: (B, D)
    hidden = X @ W1 + b1
    hidden_relu = np.maximum(hidden, 0)
    logits = hidden_relu @ W2 + b2
    return hidden, hidden_relu, logits

def train_model(X, y, D, H, C, lr, epochs, rng):
    # He init
    W1 = (rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / D)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            hidden, hidden_relu, logits = forward(W1, b1, W2, b2, xb, H)
            grad_logits = softmax_cross_entropy_grad(logits, yb)
            grad_W2 = hidden_relu.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_hidden_relu = grad_logits @ W2.T
            grad_hidden = grad_hidden_relu * (hidden > 0)
            grad_W1 = xb.T @ grad_hidden + L2 * W1
            grad_b1 = grad_hidden.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def evaluate(X, y, params, H):
    W1, b1, W2, b2 = params
    _, _, logits = forward(W1, b1, W2, b2, X, H)
    pred = np.argmax(logits, axis=1)
    return np.mean(pred == y)

def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X_raw.shape[0]
    # extract features for all
    feats_all = np.stack([extract_features(X_raw[i]) for i in range(n)])
    # split tune last 20%
    tune_size = int(n * TUNE_FRAC)
    train_size = n - tune_size
    X_train, X_tune = feats_all[:train_size], feats_all[train_size:]
    y_train, y_tune = y[:train_size], y[train_size:]
    # normalize features on train
    feat_mean = X_train.mean(axis=0).astype(np.float32)
    feat_std = X_train.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    X_train_norm = (X_train - feat_mean) / feat_std
    X_tune_norm = (X_tune - feat_mean) / feat_std
    D = X_train_norm.shape[1]
    rng = np.random.default_rng(SEED)
    best_acc = -1
    best_params = None
    best_H = None
    best_lr = None
    for H in H_GRID:
        for lr in LR_GRID:
            params = train_model(X_train_norm, y_train, D, H, C, lr, MAX_EPOCHS, rng)
            acc = evaluate(X_tune_norm, y_tune, params, H)
            if acc > best_acc:
                best_acc = acc
                best_params = params
                best_H = H
                best_lr = lr
    # retrain on full data with best hyperparameters
    X_full_norm = (feats_all - feat_mean) / feat_std
    rng_full = np.random.default_rng(SEED)
    final_params = train_model(X_full_norm, y, D, best_H, C, best_lr, MAX_EPOCHS, rng_full)
    W1, b1, W2, b2 = final_params
    # pack weights
    # magic 0x414E4F4D ("ANOM"), D, H, C
    header = struct.pack("<4i", 0x414E4F4D, D, best_H, C)
    # feature normalization
    feat_norm = np.stack([feat_mean, feat_std], axis=1).astype("<f4").tobytes()  # D x 2
    # model weights
    model_bytes = (W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes() +
                   W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes())
    out = header + feat_norm + model_bytes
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

static void extract_features(const unsigned char *bytes, float *feats) {
    // bytes: 64 uint8
    float x[64];
    for (int i = 0; i < 64; i++) x[i] = (float)bytes[i];
    float mean = 0.0f;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0f;
    float var = 0.0f;
    for (int i = 0; i < 64; i++) { float d = x[i] - mean; var += d * d; }
    float std = sqrtf(var / 64.0f);
    float max_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = fabsf(x[i+1] - x[i]);
        if (d > max_diff1) max_diff1 = d;
    }
    float max_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        float d = fabsf(x[i+2] - 2*x[i+1] + x[i]);
        if (d > max_diff2) max_diff2 = d;
    }
    float x_demean[64];
    for (int i = 0; i < 64; i++) x_demean[i] = x[i] - mean;
    int zero_cross = 0;
    for (int i = 0; i < 63; i++) {
        if (x_demean[i] * x_demean[i+1] < 0) zero_cross++;
    }
    float zc_rate = zero_cross / 63.0f;
    float acf1 = 0.0f, acf2 = 0.0f, acf3 = 0.0f;
    if (std > 0.0f) {
        float sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
        for (int i = 0; i < 63; i++) sum1 += x_demean[i] * x_demean[i+1];
        for (int i = 0; i < 62; i++) sum2 += x_demean[i] * x_demean[i+2];
        for (int i = 0; i < 61; i++) sum3 += x_demean[i] * x_demean[i+3];
        float var_norm = std * std;
        acf1 = sum1 / (63.0f * var_norm);
        acf2 = sum2 / (62.0f * var_norm);
        acf3 = sum3 / (61.0f * var_norm);
    }
    float max_val = x[0], min_val = x[0];
    for (int i = 1; i < 64; i++) {
        if (x[i] > max_val) max_val = x[i];
        if (x[i] < min_val) min_val = x[i];
    }
    float range_val = max_val - min_val;
    feats[0] = mean; feats[1] = std; feats[2] = max_diff1; feats[3] = max_diff2;
    feats[4] = (float)zero_cross; feats[5] = acf1; feats[6] = acf2; feats[7] = acf3;
    feats[8] = zc_rate; feats[9] = range_val;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 16 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int D = hd[1], H = hd[2], C = hd[3];
    if (D != 10 || C != 2 || H <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    // expected size: header 16 + feat_norm (D*2*4) + W1 (D*H*4) + b1 (H*4) + W2 (H*C*4) + b2 (C*4)
    long expected = 16 + (long)D * 2 * 4 + (long)D * H * 4 + (long)H * 4 + (long)H * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    const float *feat_mean = (const float *)(wbuf + 16);
    const float *feat_std = feat_mean + D;
    const float *W1 = feat_std + D;
    const float *b1 = W1 + (long)D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feats[10], feats_norm[10], hidden[32], hidden_relu[32], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        extract_features(xi, feats);
        for (int j = 0; j < D; j++) {
            feats_norm[j] = (feats[j] - feat_mean[j]) / feat_std[j];
        }
        // hidden = feats_norm @ W1 + b1
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int d = 0; d < D; d++) sum += feats_norm[d] * W1[(long)d * H + h];
            hidden[h] = sum;
            hidden_relu[h] = sum > 0.0f ? sum : 0.0f;
        }
        // logits = hidden_relu @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden_relu[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```