```hypothesis
Family: label-conv1d – a tiny 1D CNN with a few filters, ReLU, global max pooling, and a linear head.
Why it should win: Anomalies (spike, level shift, frequency change) are local temporal patterns; convolutions detect them translation-invariantly, while global max pooling aggregates presence anywhere in the 64-sample window. The linear baseline only sees per-position independent contributions.
Failure signal: If dev accuracy ≤ label-linear, the anomalies are either too subtle for tiny kernels or already linearly separable in the quantized domain.
```

```python
"""label-conv1d: 1D convolution + global max pool + linear classifier for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Hyperparameters chosen on last 20% of train.in (tuning split), then retrained on all train.in.
Weights format (little-endian):
  int32 magic=0x434F4E56 ('CONV'), d, K, L, C
  float32 mean[d], std[d]
  float32 conv_w[K][L], conv_b[K]
  float32 fc_w[K][C], fc_b[C]
"""
import json, math, struct, sys

import numpy as np

SEED = 1
RNG = np.random.default_rng(SEED)

# Hyperparameter grid (searched on tuning split)
GRID = {
    'K': [4, 8, 16],          # number of filters
    'L': [3, 5],              # kernel size
    'lr': [1e-3, 3e-3],
    'l2': [1e-4, 1e-5],
    'epochs': [50, 100],
    'batch': [32, 64],
}

MAGIC = 0x434F4E56  # 'CONV'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    return (X - mean) / (std + 1e-8)

def conv1d_maxpool(X, W, b):  # X: (n, d), W: (K, L), b: (K,) -> (n, K)
    n, d = X.shape
    K, L = W.shape
    out = np.empty((n, K), dtype=np.float32)
    for k in range(K):
        # valid convolution
        for i in range(d - L + 1):
            val = np.dot(X[:, i:i+L], W[k]) + b[k]
            if i == 0:
                out[:, k] = val
            else:
                np.maximum(out[:, k], val, out=out[:, k])
    return np.maximum(out, 0)  # ReLU

def softmax_cross_entropy_grad(logits, y):
    # logits: (n, C), y: (n,)
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n  # gradient w.r.t logits

def train_model(X, y, K, L, lr, l2, epochs, batch):
    n, d = X.shape
    C = 2
    # He initialization for conv
    W_conv = (RNG.normal(0, math.sqrt(2.0 / L), (K, L))).astype(np.float32)
    b_conv = np.zeros(K, np.float32)
    # Xavier for fc
    W_fc = (RNG.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / (K + C))).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(epochs):
        order = RNG.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s+batch]
            xb, yb = X[idx], y[idx]
            # forward
            h = conv1d_maxpool(xb, W_conv, b_conv)  # (b, K)
            logits = h @ W_fc + b_fc  # (b, C)
            # backward
            g_logits = softmax_cross_entropy_grad(logits, yb).astype(np.float32)  # (b, C)
            g_W_fc = h.T @ g_logits + l2 * W_fc
            g_b_fc = g_logits.sum(0)
            g_h = g_logits @ W_fc.T  # (b, K)
            # ReLU backprop
            g_h_pre = g_h * (h > 0)
            # conv backprop (max pooling: gradient routes to max position)
            # We need to know where the max came from; recompute with argmax
            bsize = xb.shape[0]
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            for k in range(K):
                # For each sample, find max position
                for i in range(bsize):
                    # compute all conv values for this sample and filter
                    vals = np.dot(xb[i, :d-L+1, None].T, W_conv[k][None, :])[0] + b_conv[k]  # (d-L+1,)
                    # Actually we need to compute properly: vals = xb[i, j:j+L] dot W_conv[k] + b_conv[k]
                    # Let's do a simple loop (K and L are small)
                    max_val = -1e30
                    max_pos = 0
                    for j in range(d - L + 1):
                        val = np.dot(xb[i, j:j+L], W_conv[k]) + b_conv[k]
                        if val > max_val:
                            max_val = val
                            max_pos = j
                    if max_val > 0:  # ReLU active
                        g = g_h_pre[i, k]
                        g_W_conv[k] += g * xb[i, max_pos:max_pos+L]
                        g_b_conv[k] += g
            g_W_conv += l2 * W_conv
            grads = [g_W_conv, g_b_conv, g_W_fc, g_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def eval_model(X, y, params):
    W_conv, b_conv, W_fc, b_fc = params
    h = conv1d_maxpool(X, W_conv, b_conv)
    logits = h @ W_fc + b_fc
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X_all.shape[1]
    C = card["classes"]
    assert C == 2

    # split: last 20% for tuning
    n = X_all.shape[0]
    split = int(0.8 * n)
    X_train, X_tune = X_all[:split], X_all[split:]
    y_train, y_tune = y_all[:split], y_all[split:]

    # compute normalization stats on full training set (will be used for final model too)
    mean = X_all.mean(axis=0).astype(np.float32)
    std = X_all.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    X_train_n = normalize(X_train.astype(np.float32), mean, std)
    X_tune_n = normalize(X_tune.astype(np.float32), mean, std)

    best_acc = -1
    best_params = None
    best_cfg = None

    for K in GRID['K']:
        for L in GRID['L']:
            for lr in GRID['lr']:
                for l2 in GRID['l2']:
                    for epochs in GRID['epochs']:
                        for batch in GRID['batch']:
                            params = train_model(X_train_n, y_train, K, L, lr, l2, epochs, batch)
                            acc = eval_model(X_tune_n, y_tune, params)
                            if acc > best_acc:
                                best_acc = acc
                                best_params = params
                                best_cfg = (K, L, lr, l2, epochs, batch)
    print(f"Best config: K={best_cfg[0]}, L={best_cfg[1]}, lr={best_cfg[2]}, l2={best_cfg[3]}, epochs={best_cfg[4]}, batch={best_cfg[5]}, tune_acc={best_acc:.4f}", file=sys.stderr)

    # Retrain on full data with best config
    X_all_n = normalize(X_all.astype(np.float32), mean, std)
    K, L, lr, l2, epochs, batch = best_cfg
    final_params = train_model(X_all_n, y_all, K, L, lr, l2, epochs, batch)
    W_conv, b_conv, W_fc, b_fc = final_params

    # Write weights.bin
    out = struct.pack("<5i", MAGIC, d, K, L, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output record: 1 byte class (0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x434F4E56, d, K, L, C
 *   float32 mean[d], std[d]
 *   float32 conv_w[K][L], conv_b[K]
 *   float32 fc_w[K][C], fc_b[C]
 */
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (C != 2 || d <= 0 || K <= 0 || L <= 0 || L > d) { fprintf(stderr, "bad weights dims\n"); return 3; }

    // Expected weight size
    long expected = 20 + (long)d * 2 * 4 + (long)K * L * 4 + (long)K * 4 + (long)K * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)K * L;
    const float *fc_w   = conv_b + K;
    const float *fc_b   = fc_w + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(d * sizeof(float));
    float *conv_out = malloc(K * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mean[j]) / std[j];
        }

        // convolution + ReLU + global max pooling
        for (int f = 0; f < K; f++) {
            float max_val = -1e30f;
            for (int j = 0; j <= d - L; j++) {
                float val = conv_b[f];
                for (int l = 0; l < L; l++) {
                    val += xnorm[j + l] * conv_w[(long)f * L + l];
                }
                if (val > max_val) max_val = val;
            }
            conv_out[f] = max_val > 0 ? max_val : 0.0f;  // ReLU
        }

        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < K; f++) {
                sum += conv_out[f] * fc_w[(long)f * C + c];
            }
            scores[c] = sum;
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(xnorm); free(conv_out); free(scores);
    if (x) free(x);
    return 0;
}
```