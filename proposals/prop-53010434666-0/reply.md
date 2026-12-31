```hypothesis
Family: label-cnn1d. A tiny 1D CNN (8 filters, kernel=5) with per-position z-score normalization, global max-pooling, and a linear head. The anomalies are local (spike) or global (level shift, frequency change); convolutions capture local shape changes better than per-byte linear weights, while max-pooling aggregates over time. The model has ~200 parameters, so it trains fast and infers with ~2k FLOPs/item. If dev accuracy does not exceed label-linear by ≥0.5 pp, the added complexity is not justified.
```
```python
"""label-cnn1d: 1D CNN for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1D(8 filters, kernel=5, stride=1, no padding) -> ReLU
             -> GlobalMaxPool -> Linear(2) -> softmax.
Weights file: magic 0x434E4E31, d, K, F, C, mean[d], std[d], W_conv[F][K], b_conv[F], W_lin[F][C], b_lin[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED = 1
KERNEL = 5
FILTERS = 8
LR = 1e-3
EPOCHS = 50
BATCH = 64
VAL_FRAC = 0.2  # last 20% of train.in for tuning


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def normalize(X, mean, std):
    return (X - mean) / std


def conv1d(x, W, b):
    # x: (N, d), W: (F, K), b: (F,) -> (N, F, d-K+1)
    N, d = x.shape
    F, K = W.shape
    out = np.zeros((N, F, d - K + 1), dtype=np.float32)
    for f in range(F):
        for k in range(K):
            out[:, f, :] += x[:, k:k + d - K + 1] * W[f, k]
        out[:, f, :] += b[f]
    return np.maximum(out, 0.0)  # ReLU


def global_max_pool(x):
    # x: (N, F, L) -> (N, F)
    return x.max(axis=2)


def linear(x, W, b):
    # x: (N, F), W: (F, C), b: (C,) -> (N, C)
    return x @ W + b


def softmax(logits):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def cross_entropy(probs, y):
    return -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()


def accuracy(probs, y):
    return (probs.argmax(axis=1) == y).mean()


def train_step(X, y, W_conv, b_conv, W_lin, b_lin, lr):
    # forward
    h = conv1d(X, W_conv, b_conv)          # (N, F, L)
    p = global_max_pool(h)                 # (N, F)
    logits = linear(p, W_lin, b_lin)       # (N, C)
    probs = softmax(logits)
    loss = cross_entropy(probs, y)
    # backward
    N = X.shape[0]
    dlogits = probs
    dlogits[np.arange(N), y] -= 1.0
    dlogits /= N
    # linear
    dW_lin = p.T @ dlogits
    db_lin = dlogits.sum(axis=0)
    dp = dlogits @ W_lin.T
    # max-pool: gradient routed to max positions
    dh = np.zeros_like(h)
    for n in range(N):
        for f in range(FILTERS):
            idx = h[n, f].argmax()
            dh[n, f, idx] = dp[n, f]
    # ReLU
    dh[h <= 0] = 0.0
    # conv
    dW_conv = np.zeros_like(W_conv)
    db_conv = np.zeros_like(b_conv)
    for f in range(FILTERS):
        for k in range(KERNEL):
            dW_conv[f, k] = (X[:, k:k + dh.shape[2]] * dh[:, f, :]).sum()
        db_conv[f] = dh[:, f, :].sum()
    # update
    W_conv -= lr * dW_conv
    b_conv -= lr * db_conv
    W_lin -= lr * dW_lin
    b_lin -= lr * db_lin
    return loss


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]
    val_n = int(n * VAL_FRAC)
    train_n = n - val_n
    # split in file order (last 20% is validation)
    X_train, X_val = X[:train_n], X[train_n:]
    y_train, y_val = y[:train_n], y[train_n:]

    # per-position normalization on training split
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    X_train_n = normalize(X_train.astype(np.float32), mean, std)
    X_val_n = normalize(X_val.astype(np.float32), mean, std)

    rng = np.random.default_rng(SEED)
    # He init for conv
    W_conv = rng.normal(0, math.sqrt(2.0 / KERNEL), (FILTERS, KERNEL)).astype(np.float32)
    b_conv = np.zeros(FILTERS, np.float32)
    # Xavier for linear
    W_lin = rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, C)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    # simple grid search on learning rate using validation split
    best_lr, best_acc = LR, -1.0
    for cand_lr in [1e-3, 3e-3, 1e-2]:
        # copy initial weights
        Wc, bc, Wl, bl = W_conv.copy(), b_conv.copy(), W_lin.copy(), b_lin.copy()
        for _ in range(EPOCHS):
            order = rng.permutation(train_n)
            for s in range(0, train_n, BATCH):
                idx = order[s:s + BATCH]
                train_step(X_train_n[idx], y_train[idx], Wc, bc, Wl, bl, cand_lr)
        # evaluate
        hv = conv1d(X_val_n, Wc, bc)
        pv = global_max_pool(hv)
        logitsv = linear(pv, Wl, bl)
        probsv = softmax(logitsv)
        acc = accuracy(probsv, y_val)
        if acc > best_acc:
            best_acc, best_lr = acc, cand_lr

    # retrain on full data with best_lr
    X_full_n = normalize(X.astype(np.float32), mean, std)
    Wc, bc, Wl, bl = W_conv.copy(), b_conv.copy(), W_lin.copy(), b_lin.copy()
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            train_step(X_full_n[idx], y[idx], Wc, bc, Wl, bl, best_lr)

    # write weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, KERNEL, FILTERS, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += Wc.astype("<f4").tobytes()
    out += bc.astype("<f4").tobytes()
    out += Wl.astype("<f4").tobytes()
    out += bl.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output record: 1 byte class (0/1).
 * Weights format: magic 0x434E4E31, d, K, F, C, mean[d], std[d], W_conv[F][K], b_conv[F], W_lin[F][C], b_lin[C] (float32 LE). */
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
    uint8_t *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 5 || F != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + (size_t)d * 4 * 2 + (size_t)F * K * 4 + (size_t)F * 4 + (size_t)F * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (size_t)F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(F * (d - K + 1) * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // conv1d + ReLU
        int L = d - K + 1;
        for (int f = 0; f < F; f++) {
            const float *Wf = W_conv + f * K;
            float b = b_conv[f];
            for (int p = 0; p < L; p++) {
                float acc = b;
                for (int kk = 0; kk < K; kk++) acc += xn[p + kk] * Wf[kk];
                conv_out[f * L + p] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f * L];
            for (int p = 1; p < L; p++) {
                float v = conv_out[f * L + p];
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = b_lin[c];
            for (int f = 0; f < F; f++) acc += pool_out[f] * W_lin[f * C + c];
            logits[c] = acc;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```