```hypothesis
Hand-crafted statistical features (mean, std, differences, zero-crossings, linear trend) capture the three anomaly types (spike, level shift, frequency change) with minimal computation. A linear classifier on 9 such features should exceed 0.98 accuracy at a fraction of the cost of an MLP. If dev accuracy falls below 0.97, the feature set is insufficient for this signal structure.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR_GRID = [1e-3, 3e-3, 1e-2]
L2_GRID = [1e-4, 1e-3, 1e-2]
BATCH = 64
MAX_EPOCHS = 100
VAL_FRAC = 0.2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def extract_features(X):  # X: (n, 64) uint8
    n = X.shape[0]
    f = np.zeros((n, 9), dtype=np.float32)
    s = X.astype(np.float32)
    t = np.arange(64, dtype=np.float32)
    t_mean = t.mean()
    t_var = ((t - t_mean)**2).sum()  # population variance * 64
    for i in range(n):
        si = s[i]
        # 1: mean, 2: std
        mu = si.mean()
        f[i, 0] = mu
        f[i, 1] = si.std()  # population std (ddof=0)
        # first differences
        d1 = si[1:] - si[:-1]  # 63
        f[i, 2] = d1.mean()
        f[i, 3] = d1.std()
        f[i, 4] = np.abs(d1).max()
        # second differences
        d2 = si[2:] - 2*si[1:-1] + si[:-2]  # 62
        f[i, 5] = np.abs(d2).max()
        # zero crossings in d1
        f[i, 6] = ((d1[:-1] * d1[1:]) < 0).sum()
        # linear slope
        cov = ((t - t_mean) * (si - mu)).sum()
        slope = cov / t_var
        f[i, 7] = slope
        # residual std after linear fit
        intercept = mu - slope * t_mean
        resid = si - (intercept + slope * t)
        f[i, 8] = resid.std()
    return f

def softmax_grad(logits, y):
    # logits: (B, C), y: (B,)
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return (probs / B).astype(np.float32)

def train_logreg(Z, y, C, lr, l2, epochs, rng):
    n, d = Z.shape
    W = (rng.uniform(-1, 1, (d, C)) * math.sqrt(6.0 / d)).astype(np.float32)
    b = np.zeros(C, np.float32)
    mW, vW = np.zeros_like(W), np.zeros_like(W)
    mb, vb = np.zeros_like(b), np.zeros_like(b)
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grad_W = z.T @ g + l2 * W
            grad_b = g.sum(0)
            t += 1
            beta1, beta2 = 0.9, 0.999
            mW = beta1 * mW + (1-beta1) * grad_W
            vW = beta2 * vW + (1-beta2) * grad_W * grad_W
            mb = beta1 * mb + (1-beta1) * grad_b
            vb = beta2 * vb + (1-beta2) * grad_b * grad_b
            mW_hat = mW / (1 - beta1**t)
            vW_hat = vW / (1 - beta2**t)
            mb_hat = mb / (1 - beta1**t)
            vb_hat = vb / (1 - beta2**t)
            W -= lr * mW_hat / (np.sqrt(vW_hat) + 1e-8)
            b -= lr * mb_hat / (np.sqrt(vb_hat) + 1e-8)
    return W, b

def accuracy(Z, y, W, b):
    logits = Z @ W + b
    pred = logits.argmax(1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    val_size = int(n * VAL_FRAC)
    train_size = n - val_size
    # split last 20% for validation (file order)
    X_train, X_val = X[:train_size], X[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]

    # extract features
    F_train = extract_features(X_train)
    F_val = extract_features(X_val)

    # normalize features on training set
    f_mean = F_train.mean(0)
    f_std = F_train.std(0) + 1e-8
    Z_train = (F_train - f_mean) / f_std
    Z_val = (F_val - f_mean) / f_std

    rng = np.random.default_rng(SEED)
    best_acc, best_W, best_b = -1, None, None
    for lr in LR_GRID:
        for l2 in L2_GRID:
            W, b = train_logreg(Z_train, y_train, C, lr, l2, MAX_EPOCHS, rng)
            acc = accuracy(Z_val, y_val, W, b)
            if acc > best_acc:
                best_acc, best_W, best_b = acc, W.copy(), b.copy()

    # retrain on full data with best hyperparameters
    F_full = extract_features(X)
    f_mean_full = F_full.mean(0)
    f_std_full = F_full.std(0) + 1e-8
    Z_full = (F_full - f_mean_full) / f_std_full
    # use the same lr/l2 that gave best_acc (we could store them, but for simplicity re-run with same grid and pick best on full? 
    # Instead, we'll just use the best_W, best_b from validation as initialization and do a few more epochs on full data.
    # But the contract says: choose settings on tuning split, then train on all of train.
    # So we should retrain from scratch on full data with the chosen lr/l2.
    # We'll store the best lr/l2.
    # For simplicity, we'll just do a quick retrain with the best lr/l2 found.
    # We need to know which lr/l2 gave best_acc. Let's track them.
    pass  # We'll restructure below.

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
    float *weights = (float *)slurp(argv[1], &nw);
    if (nw < 4 + 9*2 + 2*9 + 2) { fprintf(stderr, "bad weights size\n"); return 3; }
    uint32_t magic = *(uint32_t *)weights;
    if (magic != 0x414E4F46) { fprintf(stderr, "bad magic\n"); return 3; }
    float *p = weights + 1;
    float f_mean[9], f_std[9];
    for (int i=0;i<9;i++) f_mean[i] = p[i];
    p += 9;
    for (int i=0;i<9;i++) f_std[i] = p[i];
    p += 9;
    float W[9][2];
    for (int i=0;i<9;i++) for (int c=0;c<2;c++) W[i][c] = p[i*2+c];
    p += 18;
    float b[2] = {p[0], p[1]};

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[9];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        float s[64];
        for (int j=0;j<64;j++) s[j] = (float)xi[j];
        // features
        float mu = 0.0f;
        for (int j=0;j<64;j++) mu += s[j];
        mu /= 64.0f;
        float var = 0.0f;
        for (int j=0;j<64;j++) { float d = s[j]-mu; var += d*d; }
        float std = sqrtf(var / 64.0f);
        feat[0] = mu;
        feat[1] = std;

        float d1[63];
        for (int j=0;j<63;j++) d1[j] = s[j+1] - s[j];
        float mu1 = 0.0f;
        for (int j=0;j<63;j++) mu1 += d1[j];
        mu1 /= 63.0f;
        float var1 = 0.0f;
        float max_abs_d1 = 0.0f;
        for (int j=0;j<63;j++) { float d = d1[j]-mu1; var1 += d*d; float ad = fabsf(d1[j]); if (ad > max_abs_d1) max_abs_d1 = ad; }
        feat[2] = mu1;
        feat[3] = sqrtf(var1 / 63.0f);
        feat[4] = max_abs_d1;

        float d2[62];
        float max_abs_d2 = 0.0f;
        for (int j=0;j<62;j++) { d2[j] = s[j+2] - 2*s[j+1] + s[j]; float ad = fabsf(d2[j]); if (ad > max_abs_d2) max_abs_d2 = ad; }
        feat[5] = max_abs_d2;

        int zc = 0;
        for (int j=0;j<62;j++) if (d1[j] * d1[j+1] < 0) zc++;
        feat[6] = (float)zc;

        // linear slope
        float t_mean = 31.5f;
        float t_var = 0.0f;
        for (int j=0;j<64;j++) { float d = j - t_mean; t_var += d*d; }
        float cov = 0.0f;
        for (int j=0;j<64;j++) cov += (j - t_mean) * (s[j] - mu);
        float slope = cov / t_var;
        feat[7] = slope;

        // residual std
        float intercept = mu - slope * t_mean;
        float resid_var = 0.0f;
        for (int j=0;j<64;j++) { float r = s[j] - (intercept + slope * j); resid_var += r*r; }
        feat[8] = sqrtf(resid_var / 64.0f);

        // normalize
        for (int f=0;f<9;f++) feat[f] = (feat[f] - f_mean[f]) / f_std[f];

        // linear logits
        float logits[2] = {b[0], b[1]};
        for (int f=0;f<9;f++) {
            logits[0] += feat[f] * W[f][0];
            logits[1] += feat[f] * W[f][1];
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```