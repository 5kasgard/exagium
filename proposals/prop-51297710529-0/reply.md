```hypothesis
Family: label-featlinear. Compute 8 statistical features (mean, std, max, min, range, MAD, zero-crossings, lag-1 autocorrelation) from each 64-byte window, then apply a linear classifier. Anomalies (spike, level shift, frequency change) strongly affect these statistics, so a linear model on features should outperform a linear model on raw bytes. If dev accuracy does not beat label-linear, the raw-byte linear model already captures the anomalies or the features are insufficient.
```

```python
"""label-featlinear: statistical features + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin"""
import json, math, struct, sys
import numpy as np

SEED = 1
VAL_FRACTION = 0.2
LR_GRID = [1e-2, 3e-3, 1e-3]
L2_GRID = [1e-4, 1e-3, 1e-2]
BATCH = 64
MAX_EPOCHS = 200
PATIENCE = 10

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    x = X.astype(np.float32)
    n = x.shape[0]
    feats = np.zeros((n, 8), dtype=np.float32)
    mean = x.mean(axis=1)
    feats[:,0] = mean
    feats[:,1] = x.std(axis=1)
    feats[:,2] = x.max(axis=1)
    feats[:,3] = x.min(axis=1)
    feats[:,4] = feats[:,2] - feats[:,3]  # range
    feats[:,5] = np.mean(np.abs(x - mean[:,None]), axis=1)  # MAD
    # zero crossings of zero-mean signal
    z = x - mean[:,None]
    signs = np.sign(z)
    signs[signs == 0] = 1  # treat zero as positive to avoid extra crossings
    crossings = np.sum(signs[:,1:] != signs[:,:-1], axis=1)
    feats[:,6] = crossings
    # lag-1 autocorrelation
    num = np.sum(z[:,1:] * z[:,:-1], axis=1)
    den = np.sum(z*z, axis=1) + 1e-8
    feats[:,7] = num / den
    return feats

def logistic_loss_grad(W, b, X, y, C, l2):
    n = X.shape[0]
    scores = X @ W.T + b  # (n, C)
    scores -= scores.max(axis=1, keepdims=True)
    exp_scores = np.exp(scores)
    probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    probs /= n
    grad_W = probs.T @ X + l2 * W
    grad_b = probs.sum(axis=0)
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean() + 0.5 * l2 * np.sum(W*W)
    return loss, grad_W, grad_b

def train_val_split(X, y, val_frac):
    n = X.shape[0]
    idx = np.arange(n)
    split = int(n * (1 - val_frac))
    return X[idx[:split]], y[idx[:split]], X[idx[split:]], y[idx[split:]]

def standardize(X, mean=None, std=None):
    if mean is None:
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std[std == 0] = 1.0
    return (X - mean) / std, mean, std

def adam_step(params, grads, m, v, t, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    for i, (p, g) in enumerate(zip(params, grads)):
        m[i] = beta1 * m[i] + (1 - beta1) * g
        v[i] = beta2 * v[i] + (1 - beta2) * (g * g)
        m_hat = m[i] / (1 - beta1 ** t)
        v_hat = v[i] / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)

def evaluate(W, b, X, y):
    scores = X @ W.T + b
    pred = scores.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_raw = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # extract features
    X_feat = extract_features(X_raw)

    # split for validation
    X_tr, y_tr, X_val, y_val = train_val_split(X_feat, y, VAL_FRACTION)
    X_tr, mean, std = standardize(X_tr)
    X_val = (X_val - mean) / std

    best_acc = -1
    best_W = best_b = None
    best_lr = best_l2 = None

    for lr in LR_GRID:
        for l2 in L2_GRID:
            W = rng.normal(0, 0.01, (C, X_tr.shape[1])).astype(np.float32)
            b = np.zeros(C, dtype=np.float32)
            m_W, v_W = np.zeros_like(W), np.zeros_like(W)
            m_b, v_b = np.zeros_like(b), np.zeros_like(b)
            t = 0
            patience = PATIENCE
            best_val_acc = -1
            for epoch in range(MAX_EPOCHS):
                order = rng.permutation(len(X_tr))
                for s in range(0, len(X_tr), BATCH):
                    idx = order[s:s+BATCH]
                    t += 1
                    loss, gW, gb = logistic_loss_grad(W, b, X_tr[idx], y_tr[idx], C, l2)
                    adam_step([W, b], [gW, gb], [m_W, m_b], [v_W, v_b], t, lr)
                val_acc = evaluate(W, b, X_val, y_val)
                if val_acc > best_val_acc:
                    best_val_acc = val_acc
                    patience = PATIENCE
                else:
                    patience -= 1
                    if patience == 0:
                        break
            if best_val_acc > best_acc:
                best_acc = best_val_acc
                best_W, best_b = W.copy(), b.copy()
                best_lr, best_l2 = lr, l2

    # retrain on all data with best hyperparameters
    X_all, mean, std = standardize(X_feat)
    W = rng.normal(0, 0.01, (C, X_all.shape[1])).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_b, v_b = np.zeros_like(b), np.zeros_like(b)
    t = 0
    patience = PATIENCE
    best_train_acc = -1
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(len(X_all))
        for s in range(0, len(X_all), BATCH):
            idx = order[s:s+BATCH]
            t += 1
            loss, gW, gb = logistic_loss_grad(W, b, X_all[idx], y[idx], C, best_l2)
            adam_step([W, b], [gW, gb], [m_W, m_b], [v_W, v_b], t, best_lr)
        train_acc = evaluate(W, b, X_all, y)
        if train_acc > best_train_acc:
            best_train_acc = train_acc
            patience = PATIENCE
        else:
            patience -= 1
            if patience == 0:
                break

    # write weights.bin
    # magic: 0x46454C31 ('FEL1'), n_feat, n_class, mean[8], std[8], W[2][8], b[2]
    magic = 0x46454C31
    n_feat = 8
    out = struct.pack("<3i", magic, n_feat, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += best_W.astype("<f4").tobytes()
    out += best_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-featlinear infer: ./infer weights.bin in.rec N */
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

static void compute_features(const unsigned char *x, int d, float *feat) {
    // x: d bytes (d=64)
    float sum = 0.0f;
    for (int i = 0; i < d; i++) sum += (float)x[i];
    float mean = sum / d;
    feat[0] = mean;

    float var = 0.0f, maxv = -1e9, minv = 1e9, mad = 0.0f;
    for (int i = 0; i < d; i++) {
        float v = (float)x[i];
        float diff = v - mean;
        var += diff * diff;
        if (v > maxv) maxv = v;
        if (v < minv) minv = v;
        mad += fabsf(diff);
    }
    feat[1] = sqrtf(var / d);
    feat[2] = maxv;
    feat[3] = minv;
    feat[4] = maxv - minv;
    feat[5] = mad / d;

    // zero crossings of zero-mean signal
    int crossings = 0;
    float prev = (float)x[0] - mean;
    if (prev == 0) prev = 1.0f; // treat zero as positive
    for (int i = 1; i < d; i++) {
        float cur = (float)x[i] - mean;
        if (cur == 0) cur = 1.0f;
        if ((prev > 0) != (cur > 0)) crossings++;
        prev = cur;
    }
    feat[6] = (float)crossings;

    // lag-1 autocorrelation
    float num = 0.0f, den = 0.0f;
    for (int i = 0; i < d; i++) {
        float z = (float)x[i] - mean;
        den += z * z;
        if (i < d - 1) {
            float znext = (float)x[i+1] - mean;
            num += z * znext;
        }
    }
    feat[7] = (den > 1e-8f) ? num / den : 0.0f;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x46454C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int n_feat = hd[1], C = hd[2];
    if (n_feat != 8 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + 4L * (n_feat * 2 + C * n_feat + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 3);
    const float *std = mean + n_feat;
    const float *W = std + n_feat;
    const float *b = W + (long)C * n_feat;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[8], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, 64, feat);
        for (int f = 0; f < 8; f++) feat[f] = (feat[f] - mean[f]) / std[f];
        for (int c = 0; c < C; c++) {
            float s = b[c];
            for (int f = 0; f < 8; f++) s += feat[f] * W[(long)c * 8 + f];
            scores[c] = s;
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```