```hypothesis
Family "anomfeat_mlp": extract 10 handcrafted features (mean, std, max, min, first-difference mean/std/max/min, zero-crossings, lag-1 autocorrelation) from each 64-byte window, then classify with a 1-hidden-layer ReLU MLP (16 hidden units). These features directly target the three anomaly types (spike → max/min/diff extremes, level shift → mean/std, frequency change → zero-crossings/autocorr) and are far cheaper than raw-byte models. If dev accuracy falls below 0.97, the feature set is insufficient for the task.
```

```python
"""anomfeat_mlp: feature-based MLP for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Features: 10 stats from 64-byte window. MLP: 10->16->2, ReLU, Adam.
Weights: magic 0x414E4F4D, n_feat, H, C, feat_mean[10], feat_std[10], W1[10*16], b1[16], W2[16*2], b2[2] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS = 3e-3, 1e-4, 64, 100
HIDDEN = 16
VAL_FRAC = 0.2  # last 20% for tuning split

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, 10), dtype=np.float32)
    xf = X.astype(np.float32)
    for i in range(n):
        x = xf[i]
        mean = x.mean()
        std = x.std()
        f[i, 0] = mean
        f[i, 1] = std
        f[i, 2] = x.max()
        f[i, 3] = x.min()
        diff = x[1:] - x[:-1]
        f[i, 4] = diff.mean()
        f[i, 5] = diff.std()
        f[i, 6] = diff.max()
        f[i, 7] = diff.min()
        centered = x - mean
        signs = np.sign(centered)
        f[i, 8] = np.sum(signs[1:] * signs[:-1] < 0)
        if std > 0:
            f[i, 9] = np.mean((x[:-1] - mean) * (x[1:] - mean)) / (std * std)
        else:
            f[i, 9] = 0.0
    return f

def train_mlp(Z, y, n_features, hidden, classes, rng, epochs):
    # Z: (n, n_features) float32, y: (n,) int64
    n = Z.shape[0]
    W1 = (rng.uniform(-1, 1, (n_features, hidden)) * math.sqrt(6.0 / n_features)).astype(np.float32)
    b1 = np.zeros(hidden, np.float32)
    W2 = (rng.uniform(-1, 1, (hidden, classes)) * math.sqrt(6.0 / hidden)).astype(np.float32)
    b2 = np.zeros(classes, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (a > 0)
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
    return params

def accuracy(Z, y, params):
    W1, b1, W2, b2 = params
    a = Z @ W1 + b1
    h = np.maximum(a, 0)
    logits = h @ W2 + b2
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_total = X.shape[0]
    n_val = int(n_total * VAL_FRAC)
    n_train = n_total - n_val
    # tuning split: last 20% in file order
    X_train, X_val = X[:n_train], X[n_train:]
    y_train, y_val = y[:n_train], y[n_train:]

    # extract features
    F_train = extract_features(X_train)
    F_val = extract_features(X_val)
    # normalize using training statistics
    feat_mean = F_train.mean(axis=0).astype(np.float32)
    feat_std = F_train.std(axis=0).astype(np.float32)
    feat_std[feat_std == 0] = 1.0
    Z_train = (F_train - feat_mean) / feat_std
    Z_val = (F_val - feat_mean) / feat_std

    rng = np.random.default_rng(SEED)
    # first pass on training split to find best epoch
    best_epoch, best_acc = 0, 0.0
    params = None
    for epoch in range(1, MAX_EPOCHS + 1):
        params = train_mlp(Z_train, y_train, 10, HIDDEN, 2, rng, 1)
        acc = accuracy(Z_val, y_val, params)
        if acc > best_acc:
            best_acc, best_epoch = acc, epoch
    # retrain on full data for best_epoch epochs
    F_full = extract_features(X)
    Z_full = (F_full - feat_mean) / feat_std
    rng2 = np.random.default_rng(SEED + 1)
    final_params = train_mlp(Z_full, y, 10, HIDDEN, 2, rng2, best_epoch)
    W1, b1, W2, b2 = final_params

    # write weights
    magic = 0x414E4F4D  # 'ANOM'
    out = struct.pack("<4i", magic, 10, HIDDEN, 2)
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
/* anomfeat_mlp inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    float sum = 0.0f, sum2 = 0.0f;
    float maxv = -1e9f, minv = 1e9f;
    for (int i = 0; i < 64; i++) {
        float v = (float)x[i];
        sum += v;
        sum2 += v * v;
        if (v > maxv) maxv = v;
        if (v < minv) minv = v;
    }
    float mean = sum / 64.0f;
    float std = sqrtf(sum2 / 64.0f - mean * mean);
    feat[0] = mean;
    feat[1] = std;
    feat[2] = maxv;
    feat[3] = minv;

    float diff_sum = 0.0f, diff_sum2 = 0.0f;
    float diff_max = -1e9f, diff_min = 1e9f;
    for (int i = 1; i < 64; i++) {
        float d = (float)x[i] - (float)x[i-1];
        diff_sum += d;
        diff_sum2 += d * d;
        if (d > diff_max) diff_max = d;
        if (d < diff_min) diff_min = d;
    }
    feat[4] = diff_sum / 63.0f;
    feat[5] = sqrtf(diff_sum2 / 63.0f - feat[4] * feat[4]);
    feat[6] = diff_max;
    feat[7] = diff_min;

    int zero_cross = 0;
    float prev_sign = (x[0] > mean) ? 1.0f : ((x[0] < mean) ? -1.0f : 0.0f);
    for (int i = 1; i < 64; i++) {
        float cur_sign = (x[i] > mean) ? 1.0f : ((x[i] < mean) ? -1.0f : 0.0f);
        if (prev_sign * cur_sign < 0) zero_cross++;
        prev_sign = cur_sign;
    }
    feat[8] = (float)zero_cross;

    float autocorr = 0.0f;
    if (std > 0) {
        float cov = 0.0f;
        for (int i = 1; i < 64; i++) {
            cov += ((float)x[i-1] - mean) * ((float)x[i] - mean);
        }
        autocorr = cov / 63.0f / (std * std);
    }
    feat[9] = autocorr;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int n_feat = hd[1], H = hd[2], C = hd[3];
    if (n_feat != 10 || H != 16 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (n_feat * 2 + n_feat * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *feat_mean = (const float *)(hd + 4);
    const float *feat_std = feat_mean + n_feat;
    const float *W1 = feat_std + n_feat;
    const float *b1 = W1 + (long)n_feat * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[10], hidden[16], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, feat);
        for (int j = 0; j < n_feat; j++) {
            feat[j] = (feat[j] - feat_mean[j]) / feat_std[j];
        }
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < n_feat; j++) sum += feat[j] * W1[(long)j * H + h];
            hidden[h] = sum > 0 ? sum : 0;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(long)h * C + c];
            logits[c] = sum;
        }
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```