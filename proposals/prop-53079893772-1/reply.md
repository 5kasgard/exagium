```hypothesis
Family: label-dct (DCT features + logistic regression).
Why: The input windows are 64-sample quantized sinusoids; anomalies are spikes, level shifts, or frequency changes. The first few DCT-II coefficients compactly represent the sinusoid's amplitude, frequency, and DC level, making anomalies linearly separable in a low-dimensional space. A linear model on 8 DCT coefficients uses 512 multiply-adds per item (vs 128 for label-linear) but with far fewer parameters (8*64+8*2 vs 64*256*2), reducing overfitting and improving accuracy on the 10% anomaly rate.
Failure: If dev accuracy does not exceed label-linear (or matches it with higher instruction count), the hypothesis is wrong.
```

```python
"""label-dct: DCT feature extraction + logistic regression for anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Exports: magic(0x44435401), K, d, C, DCT_matrix[K*d], feat_mean[K], feat_std[K], W[K*C], b[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
K_CANDIDATES = [4, 6, 8, 10, 12]  # number of DCT coefficients to try
L2_CANDIDATES = [1e-4, 1e-3, 1e-2]  # regularization strengths


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dct_matrix(d, K):
    """Orthogonal DCT-II matrix (K x d)."""
    n = np.arange(d)
    k = np.arange(K).reshape(-1, 1)
    # DCT-II orthogonal normalization
    coeff = np.cos(np.pi * k * (n + 0.5) / d)
    scale = np.sqrt(2.0 / d)
    scale[0] = np.sqrt(1.0 / d)
    return (coeff * scale[:, None]).astype(np.float32)


def train_lr(X, y, C, rng, lr=LR, l2=L2, batch=BATCH, max_epochs=MAX_EPOCHS, samples=SAMPLES):
    """Train linear softmax with Adam. X: (n, K), y: (n,). Returns W (K, C), b (C)."""
    n, K = X.shape
    W = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    epochs = min(max_epochs, math.ceil(samples / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            x, yy = X[idx], y[idx]
            logits = x @ W + b
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad = probs / len(yy)
            gW = x.T @ grad + l2 * W
            gb = grad.sum(0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [gW, gb])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return W, b


def evaluate(X, y, W, b):
    logits = X @ W + b
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # read all training data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    # split: last 20% for tuning (by file order)
    split = int(0.8 * n)
    X_train, y_train = X_bytes[:split], y[:split]
    X_tune, y_tune = X_bytes[split:], y[split:]

    # convert to float (0-255)
    X_train_f = X_train.astype(np.float32)
    X_tune_f = X_tune.astype(np.float32)

    best_acc = -1
    best_K = 8
    best_l2 = L2
    best_W = None
    best_b = None
    best_mean = None
    best_std = None
    best_DCT = None

    rng = np.random.default_rng(SEED)
    for K in K_CANDIDATES:
        DCT = dct_matrix(d, K)
        # compute features
        feat_train = X_train_f @ DCT.T  # (n_train, K)
        feat_tune = X_tune_f @ DCT.T
        # standardize features on training set
        mean = feat_train.mean(axis=0)
        std = feat_train.std(axis=0) + 1e-8
        feat_train_s = (feat_train - mean) / std
        feat_tune_s = (feat_tune - mean) / std
        for l2 in L2_CANDIDATES:
            W, b = train_lr(feat_train_s, y_train, C, rng, l2=l2)
            acc = evaluate(feat_tune_s, y_tune, W, b)
            if acc > best_acc:
                best_acc = acc
                best_K = K
                best_l2 = l2
                best_W = W.copy()
                best_b = b.copy()
                best_mean = mean.copy()
                best_std = std.copy()
                best_DCT = DCT.copy()
    print(f"Selected K={best_K}, l2={best_l2}, tune_acc={best_acc:.4f}", file=sys.stderr)

    # retrain on all data with best hyperparameters
    X_all_f = X_bytes.astype(np.float32)
    feat_all = X_all_f @ best_DCT.T
    feat_all_s = (feat_all - best_mean) / best_std
    rng = np.random.default_rng(SEED)
    W, b = train_lr(feat_all_s, y, C, rng, l2=best_l2)

    # pack weights
    # magic, K, d, C (int32)
    hdr = struct.pack("<4i", 0x44435401, best_K, d, C)
    # DCT matrix (K*d) row-major float32
    dct_bytes = best_DCT.astype("<f4").tobytes()
    # feature mean, std (K each)
    mean_bytes = best_mean.astype("<f4").tobytes()
    std_bytes = best_std.astype("<f4").tobytes()
    # classifier weights (K*C) row-major, bias (C)
    W_bytes = W.astype("<f4").tobytes()
    b_bytes = b.astype("<f4").tobytes()
    out = hdr + dct_bytes + mean_bytes + std_bytes + W_bytes + b_bytes
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-dct inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x44435401) { fprintf(stderr, "bad magic\n"); return 3; }
    int K = hd[1], d = hd[2], C = hd[3];
    if (K <= 0 || d <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16L
        + 4L * K * d          // DCT matrix
        + 4L * K              // mean
        + 4L * K              // std
        + 4L * K * C          // W
        + 4L * C;             // b
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *DCT = (const float *)(wb + 16);
    const float *mean = DCT + (long)K * d;
    const float *std = mean + K;
    const float *W = std + K;
    const float *b = W + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *feat = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // compute DCT features: feat = DCT * xi (xi as float 0..255)
        for (int j = 0; j < K; j++) {
            float sum = 0.0f;
            const float *row = DCT + (long)j * d;
            for (int n = 0; n < d; n++) sum += row[n] * (float)xi[n];
            feat[j] = (sum - mean[j]) / std[j];
        }
        // linear classifier
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int j = 0; j < K; j++) sum += feat[j] * W[(long)j * C + c];
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```