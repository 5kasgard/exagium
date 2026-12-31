```hypothesis
The anomaly detection task involves temporal patterns (spikes, level shifts, frequency changes) that a linear model cannot capture well. A tiny 1D CNN with a few filters, ReLU, and global max pooling can learn local temporal features and should achieve higher dev accuracy than label-linear while remaining extremely fast and small. If dev accuracy does not exceed label-linear by at least 0.5%, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameter grid for tuning on the last 20% of train.in
GRID = [
    {"F": 4, "K": 3, "lr": 1e-3},
    {"F": 8, "K": 3, "lr": 1e-3},
    {"F": 16, "K": 3, "lr": 1e-3},
    {"F": 4, "K": 5, "lr": 1e-3},
    {"F": 8, "K": 5, "lr": 1e-3},
    {"F": 16, "K": 5, "lr": 1e-3},
]
SEED = 1
BATCH = 64
EPOCHS_TUNE = 20
EPOCHS_FULL = 100
L2 = 1e-4
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def normalize(X, mean, std):
    return (X - mean) / std


def conv1d_forward(X, W, b):  # X: (N, d), W: (F, K), b: (F,)
    N, d = X.shape
    F, K = W.shape
    out_len = d - K + 1
    out = np.zeros((N, out_len, F), dtype=np.float32)
    for f in range(F):
        for t in range(out_len):
            out[:, t, f] = np.dot(X[:, t:t+K], W[f]) + b[f]
    return out


def conv1d_backward(dout, X, W):  # dout: (N, out_len, F), X: (N, d), W: (F, K)
    N, d = X.shape
    F, K = W.shape
    out_len = d - K + 1
    dW = np.zeros_like(W)
    db = np.zeros(F, dtype=np.float32)
    dX = np.zeros_like(X)
    for f in range(F):
        for t in range(out_len):
            df = dout[:, t, f]
            db[f] += df.sum()
            dW[f] += np.dot(df, X[:, t:t+K])
            dX[:, t:t+K] += np.outer(df, W[f])
    return dX, dW, db


def linear_forward(X, W, b):  # X: (N, F), W: (F, C), b: (C,)
    return X @ W + b


def linear_backward(dout, X, W):  # dout: (N, C), X: (N, F), W: (F, C)
    dW = X.T @ dout
    db = dout.sum(axis=0)
    dX = dout @ W.T
    return dX, dW, db


def softmax_cross_entropy_grad(logits, y):
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N


def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()


def train_model(X, y, mean, std, cfg, epochs, rng):
    N, d = X.shape
    F, K = cfg["F"], cfg["K"]
    C = 2
    # init
    W_conv = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_lin = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for ep in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]
            # forward
            xn = normalize(xb, mean, std)
            conv_out = conv1d_forward(xn, W_conv, b_conv)
            relu_out = np.maximum(conv_out, 0)
            pooled = relu_out.max(axis=1)
            logits = linear_forward(pooled, W_lin, b_lin)
            # loss grad
            dlogits = softmax_cross_entropy_grad(logits, yb)
            # backward
            dpooled, dW_lin, db_lin = linear_backward(dlogits, pooled, W_lin)
            drelu = dpooled[:, None, :] * (conv_out > 0)
            dxn, dW_conv, db_conv = conv1d_backward(drelu, xn, W_conv)
            # L2
            dW_conv += L2 * W_conv
            dW_lin += L2 * W_lin
            grads = [dW_conv, db_conv, dW_lin, db_lin]
            # Adam update
            t += 1
            lr = cfg["lr"]
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * g
                v[i] = BETA2 * v[i] + (1 - BETA2) * (g * g)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + EPS)
    return params


def evaluate(X, y, mean, std, params):
    F, K = params[0].shape
    N, d = X.shape
    out_len = d - K + 1
    correct = 0
    for s in range(0, N, BATCH):
        xb = X[s:s+BATCH]
        yb = y[s:s+BATCH]
        xn = normalize(xb, mean, std)
        conv_out = conv1d_forward(xn, params[0], params[1])
        relu_out = np.maximum(conv_out, 0)
        pooled = relu_out.max(axis=1)
        logits = linear_forward(pooled, params[2], params[3])
        correct += (logits.argmax(axis=1) == yb).sum()
    return correct / N


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X_all.shape[1]
    C = card["classes"]
    assert C == 2
    # split: last 20% for tuning
    n = len(X_all)
    split = int(0.8 * n)
    X_train, y_train = X_all[:split], y_all[:split]
    X_tune, y_tune = X_all[split:], y_all[split:]
    rng = np.random.default_rng(SEED)
    # compute mean/std on full train for final model, but for tuning use train split
    best_acc = -1
    best_cfg = None
    best_params = None
    for cfg in GRID:
        mean = X_train.mean(axis=0).astype(np.float32)
        std = X_train.std(axis=0).astype(np.float32)
        std[std == 0] = 1.0
        params = train_model(X_train, y_train, mean, std, cfg, EPOCHS_TUNE, rng)
        acc = evaluate(X_tune, y_tune, mean, std, params)
        if acc > best_acc:
            best_acc = acc
            best_cfg = cfg
            best_params = params
            best_mean, best_std = mean, std
    # retrain on full data with best config
    mean_full = X_all.mean(axis=0).astype(np.float32)
    std_full = X_all.std(axis=0).astype(np.float32)
    std_full[std_full == 0] = 1.0
    final_params = train_model(X_all, y_all, mean_full, std_full, best_cfg, EPOCHS_FULL, rng)
    # save weights
    F, K = best_cfg["F"], best_cfg["K"]
    W_conv, b_conv, W_lin, b_lin = final_params
    # format: magic, d, F, K, C, mean[d], std[d], W_conv[F][K], b_conv[F], W_lin[F][C], b_lin[C]
    magic = 0x54434E31  # 'TCN1'
    header = struct.pack("<5i", magic, d, F, K, C)
    body = (
        mean_full.astype("<f4").tobytes() +
        std_full.astype("<f4").tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_lin.astype("<f4").tobytes() +
        b_lin.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x54434E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 20 + (size_t)d * 4 * 2 + (size_t)F * K * 4 + (size_t)F * 4 + (size_t)F * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: %ld vs %zu\n", nw, expected); return 3; }
    const float *mean = (const float *)(wb + 20);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (size_t)F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc((d - K + 1) * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }
        // conv1d
        int out_len = d - K + 1;
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K;
            float bf = b_conv[f];
            for (int t = 0; t < out_len; t++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) {
                    sum += xn[t + kk] * wf[kk];
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }
        // global max pooling
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int t = 0; t < out_len; t++) {
                float v = conv_out[t * F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * W_lin[f * C + c];
            }
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```