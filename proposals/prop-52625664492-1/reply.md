```hypothesis
Family: feat-mlp-tiny. A tiny MLP on 20 hand-crafted time-series features (mean, variance, autocorrelations up to lag 8, difference statistics, zero-crossings) extracted from the 64-sample window. The features capture spikes, level shifts, and frequency changes. A 16-unit ReLU hidden layer adds nonlinearity. Expect dev accuracy >0.98 at <10k instructions/item. If accuracy <= label-linear or cost >20k, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 12345
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 10
HIDDEN = 16
VAL_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def decode_window(bytes64):
    # (x+4)/8*255 -> x = byte/255*8 - 4
    return (np.frombuffer(bytes64, dtype=np.uint8).astype(np.float32) / 255.0 * 8.0 - 4.0)

def extract_features(x):
    # x: float32[64]
    n = len(x)
    feats = []
    # 1 mean
    feats.append(x.mean())
    # 2 variance
    feats.append(x.var())
    # 3 min
    feats.append(x.min())
    # 4 max
    feats.append(x.max())
    # 5 range
    feats.append(x.max() - x.min())
    # 6 mean absolute first difference
    diff1 = np.abs(np.diff(x))
    feats.append(diff1.mean())
    # 7 max absolute first difference
    feats.append(diff1.max())
    # 8 mean absolute second difference
    diff2 = np.abs(x[2:] - 2*x[1:-1] + x[:-2])
    feats.append(diff2.mean())
    # 9-16 autocorrelations lag 1..8
    xc = x - x.mean()
    denom = np.dot(xc, xc) + 1e-8
    for lag in range(1, 9):
        num = np.dot(xc[:-lag], xc[lag:])
        feats.append(num / denom)
    # 17 zero crossings
    zc = np.sum((xc[:-1] * xc[1:]) < 0)
    feats.append(float(zc))
    # 18 peak-to-peak (same as range)
    feats.append(float(x.max() - x.min()))
    # 19 energy
    feats.append(np.dot(x, x))
    # 20 index of max absolute value (normalized)
    feats.append(float(np.argmax(np.abs(x))) / 63.0)
    return np.array(feats, dtype=np.float32)

def standardize(X, mean, std):
    return (X - mean) / (std + 1e-8)

def softmax(logits):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)

def cross_entropy_grad(probs, y):
    # probs: (B, C), y: (B,)
    grad = probs.copy()
    grad[np.arange(len(y)), y] -= 1.0
    return grad / len(y)

def accuracy(logits, y):
    return np.mean(np.argmax(logits, axis=1) == y)

def train_mlp(X, y, X_val, y_val, hidden, lr, l2, batch, max_epochs, patience, rng):
    n, d = X.shape
    C = 2
    # init
    W1 = (rng.uniform(-1, 1, (d, hidden)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(hidden, np.float32)
    W2 = (rng.uniform(-1, 1, (hidden, C)) * math.sqrt(6.0 / hidden)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    best_val_acc = -1
    best_params = None
    wait = 0
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb, yb = X[idx], y[idx]
            # forward
            h = xb @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            probs = softmax(logits)
            # grad
            g = cross_entropy_grad(probs, yb)  # (B, C)
            # backprop
            grad_W2 = h_relu.T @ g + l2 * W2
            grad_b2 = g.sum(axis=0)
            grad_h = g @ W2.T
            grad_h[h <= 0] = 0
            grad_W1 = xb.T @ grad_h + l2 * W1
            grad_b1 = grad_h.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation
        h_val = X_val @ W1 + b1
        h_val_relu = np.maximum(h_val, 0)
        logits_val = h_val_relu @ W2 + b2
        val_acc = accuracy(logits_val, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break
    if best_params is not None:
        params = best_params
    return params

def main():
    card = json.load(open(sys.argv[1]))
    train_in = sys.argv[2]
    train_key = sys.argv[3]
    out_path = sys.argv[4]

    X_bytes = records(train_in)
    y_bytes = records(train_key)
    n = len(X_bytes)
    assert n == len(y_bytes)

    # extract features
    feats = np.zeros((n, 20), dtype=np.float32)
    labels = np.zeros(n, dtype=np.int64)
    for i in range(n):
        feats[i] = extract_features(decode_window(X_bytes[i]))
        labels[i] = y_bytes[i][0]

    # split last 20% for validation (file order)
    val_start = int(n * (1 - VAL_FRAC))
    X_train, X_val = feats[:val_start], feats[val_start:]
    y_train, y_val = labels[:val_start], labels[val_start:]

    # standardize on train
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    X_train = standardize(X_train, mean, std)
    X_val = standardize(X_val, mean, std)

    rng = np.random.default_rng(SEED)
    params = train_mlp(X_train, y_train, X_val, y_val, HIDDEN, LR, L2, BATCH, MAX_EPOCHS, PATIENCE, rng)
    W1, b1, W2, b2 = params

    # write weights
    # magic "FEAT" = 0x54414546? Actually little-endian: 'F','E','A','T' -> 0x54414546
    magic = 0x54414546
    version = 1
    F = 20
    H = HIDDEN
    C = 2
    header = struct.pack("<5i", magic, version, F, H, C)
    # feature means and stds
    feat_means = mean.astype('<f4').tobytes()
    feat_stds = std.astype('<f4').tobytes()
    # model weights
    W1_bytes = W1.astype('<f4').tobytes()
    b1_bytes = b1.astype('<f4').tobytes()
    W2_bytes = W2.astype('<f4').tobytes()
    b2_bytes = b2.astype('<f4').tobytes()
    out = header + feat_means + feat_stds + W1_bytes + b1_bytes + W2_bytes + b2_bytes
    open(out_path, "wb").write(out)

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

static void decode_window(const unsigned char *bytes64, float *out) {
    for (int i = 0; i < 64; i++) {
        out[i] = (bytes64[i] / 255.0f) * 8.0f - 4.0f;
    }
}

static void extract_features(const float *x, float *feats) {
    float sum = 0.0f, sum2 = 0.0f;
    float minv = x[0], maxv = x[0];
    for (int i = 0; i < 64; i++) {
        float v = x[i];
        sum += v;
        sum2 += v * v;
        if (v < minv) minv = v;
        if (v > maxv) maxv = v;
    }
    float mean = sum / 64.0f;
    float var = sum2 / 64.0f - mean * mean;
    feats[0] = mean;
    feats[1] = var;
    feats[2] = minv;
    feats[3] = maxv;
    feats[4] = maxv - minv;

    float mean_abs_diff1 = 0.0f, max_abs_diff1 = 0.0f;
    for (int i = 0; i < 63; i++) {
        float d = fabsf(x[i+1] - x[i]);
        mean_abs_diff1 += d;
        if (d > max_abs_diff1) max_abs_diff1 = d;
    }
    mean_abs_diff1 /= 63.0f;
    feats[5] = mean_abs_diff1;
    feats[6] = max_abs_diff1;

    float mean_abs_diff2 = 0.0f;
    for (int i = 0; i < 62; i++) {
        mean_abs_diff2 += fabsf(x[i+2] - 2*x[i+1] + x[i]);
    }
    mean_abs_diff2 /= 62.0f;
    feats[7] = mean_abs_diff2;

    // autocorrelations lag 1..8
    float xc[64];
    for (int i = 0; i < 64; i++) xc[i] = x[i] - mean;
    float denom = 0.0f;
    for (int i = 0; i < 64; i++) denom += xc[i] * xc[i];
    denom += 1e-8f;
    for (int lag = 1; lag <= 8; lag++) {
        float num = 0.0f;
        for (int i = 0; i < 64 - lag; i++) num += xc[i] * xc[i+lag];
        feats[7 + lag] = num / denom;
    }

    // zero crossings
    int zc = 0;
    for (int i = 0; i < 63; i++) {
        if (xc[i] * xc[i+1] < 0) zc++;
    }
    feats[16] = (float)zc;

    // peak-to-peak (same as range)
    feats[17] = maxv - minv;

    // energy
    feats[18] = sum2;

    // index of max absolute value
    float max_abs = 0.0f;
    int max_idx = 0;
    for (int i = 0; i < 64; i++) {
        float a = fabsf(x[i]);
        if (a > max_abs) { max_abs = a; max_idx = i; }
    }
    feats[19] = max_idx / 63.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wdata = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wdata;
    if (nw < 20 || hd[0] != 0x54414546 || hd[1] != 1) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[2], H = hd[3], C = hd[4];
    if (F != 20 || C != 2) { fprintf(stderr, "unexpected feature/class count\n"); return 3; }
    long expected = 20 + (long)F * 4 + (long)F * 4 + (long)F * H * 4 + (long)H * 4 + (long)H * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_means = (const float *)(hd + 5);
    const float *feat_stds = feat_means + F;
    const float *W1 = feat_stds + F;
    const float *b1 = W1 + (long)F * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * F);
    float *std_feat = malloc(sizeof(float) * F);
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        float window[64];
        decode_window(xi, window);
        extract_features(window, feat);
        for (int j = 0; j < F; j++) {
            std_feat[j] = (feat[j] - feat_means[j]) / (feat_stds[j] + 1e-8f);
        }
        // hidden layer
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < F; j++) sum += std_feat[j] * W1[(long)j * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        // output layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```