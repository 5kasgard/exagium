```hypothesis
Family: label-cnn1d. A tiny 1D CNN (few filters, kernel 3–7) with global average pooling and a linear head exploits the temporal structure of the 64-sample sinusoids. Anomalies (spikes, level shifts, frequency changes) are local or global temporal patterns that a linear per-position model cannot capture. The model is small (≈100 params), so inference stays fast. If dev accuracy does not beat label-linear by ≥1 pp, the temporal-structure hypothesis is falsified.
```

```python
"""label-cnn1d: 1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: Conv1D (F filters, kernel K, no padding) -> ReLU -> GlobalAvgPool -> Linear(2).
Hyperparameters F,K chosen on last 20% of train.in (tuning split), then retrained on all train.
Weights format: magic 0x434E4E31, uint32 F, uint32 K, then float32 arrays:
  conv_w[F*K], conv_b[F], fc_w[2*F], fc_b[2]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, BETA1, BETA2, EPS = 1e-3, 0.9, 0.999, 1e-8
BATCH = 64
MAX_EPOCHS = 100
TUNE_EPOCHS = 20
F_GRID = [4, 8, 16]
K_GRID = [3, 5, 7]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(x):
    # x: uint8 array -> float32 in [-1, 1]
    return (x.astype(np.float32) - 127.5) / 127.5

def sliding_window(x, k):
    # x: (n, 64) -> (n, 64-k+1, k)
    n, l = x.shape
    out = np.lib.stride_tricks.sliding_window_view(x, k, axis=1)
    return out  # (n, L, k)

def forward(x, conv_w, conv_b, fc_w, fc_b):
    # x: (n, 64) float32
    n = x.shape[0]
    F, K = conv_w.shape
    L = 64 - K + 1
    # conv
    xw = sliding_window(x, K)  # (n, L, K)
    # (n, L, K) @ (F, K)^T -> (n, L, F)
    conv_out = np.einsum('nlk,fk->nlf', xw, conv_w) + conv_b  # (n, L, F)
    relu = np.maximum(conv_out, 0.0)
    # global avg pool
    pool = relu.mean(axis=1)  # (n, F)
    # linear
    logits = pool @ fc_w.T + fc_b  # (n, 2)
    return logits, pool, relu, conv_out

def loss_grad(logits, y):
    # softmax cross-entropy gradient
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n  # (n, 2)

def backward(x, y, conv_w, conv_b, fc_w, fc_b, logits, pool, relu, conv_out):
    n = x.shape[0]
    F, K = conv_w.shape
    L = 64 - K + 1
    # grad on logits
    g_logits = loss_grad(logits, y)  # (n, 2)
    # grad on fc
    g_fc_w = g_logits.T @ pool  # (2, F)
    g_fc_b = g_logits.sum(axis=0)  # (2,)
    # grad on pool
    g_pool = g_logits @ fc_w  # (n, F)
    # grad on relu (after pool)
    g_relu = g_pool[:, None, :] / L  # (n, 1, F) -> broadcast to (n, L, F)
    g_relu = g_relu * (conv_out > 0)  # (n, L, F)
    # grad on conv_out = g_relu
    # grad on conv_w and conv_b
    xw = sliding_window(x, K)  # (n, L, K)
    g_conv_w = np.einsum('nlf,nlk->fk', g_relu, xw)  # (F, K)
    g_conv_b = g_relu.sum(axis=(0, 1))  # (F,)
    return g_conv_w, g_conv_b, g_fc_w, g_fc_b

def train_model(X, y, F, K, epochs, rng):
    n = X.shape[0]
    # init
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.uniform(-1, 1, (2, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(2, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, pool, relu, conv_out = forward(xb, conv_w, conv_b, fc_w, fc_b)
            g_conv_w, g_conv_b, g_fc_w, g_fc_b = backward(xb, yb, conv_w, conv_b, fc_w, fc_b, logits, pool, relu, conv_out)
            grads = [g_conv_w, g_conv_b, g_fc_w, g_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= BETA1; m += (1 - BETA1) * gr
                v *= BETA2; v += (1 - BETA2) * gr * gr
                m_hat = m / (1 - BETA1 ** t)
                v_hat = v / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)
    return params

def evaluate(X, y, params):
    conv_w, conv_b, fc_w, fc_b = params
    logits, _, _, _ = forward(X, conv_w, conv_b, fc_w, fc_b)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    X = normalize(X_bytes)
    n = X.shape[0]
    # tuning split: last 20%
    tune_n = n // 5
    train_X, tune_X = X[:-tune_n], X[-tune_n:]
    train_y, tune_y = y[:-tune_n], y[-tune_n:]
    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_params = None
    best_F, best_K = None, None
    # grid search
    for F in F_GRID:
        for K in K_GRID:
            if K > 64:
                continue
            params = train_model(train_X, train_y, F, K, TUNE_EPOCHS, rng)
            acc = evaluate(tune_X, tune_y, params)
            if acc > best_acc:
                best_acc = acc
                best_params = params
                best_F, best_K = F, K
    # retrain on full data
    final_params = train_model(X, y, best_F, best_K, MAX_EPOCHS, rng)
    conv_w, conv_b, fc_w, fc_b = final_params
    # write weights
    magic = 0x434E4E31  # 'CNN1' little-endian
    header = struct.pack("<3I", magic, best_F, best_K)
    body = (
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        fc_w.astype("<f4").tobytes() +
        fc_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (nw < 12) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int F = hd[1], K = hd[2];
    if (F <= 0 || K <= 0 || K > 64) { fprintf(stderr, "bad F/K\n"); return 3; }
    int L = 64 - K + 1;
    size_t expected = 12 + 4 * (F * K + F + 2 * F + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *p = (float *)(wb + 12);
    float *conv_w = p; p += F * K;
    float *conv_b = p; p += F;
    float *fc_w = p; p += 2 * F;
    float *fc_b = p;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_f = malloc(64 * sizeof(float));
    float *conv_out = malloc(L * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(2 * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        // normalize to [-1,1]
        for (int j = 0; j < 64; j++) in_f[j] = (xi[j] - 127.5f) / 127.5f;
        // conv + ReLU
        for (int f = 0; f < F; f++) {
            float bias = conv_b[f];
            for (int l = 0; l < L; l++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) sum += in_f[l + kk] * conv_w[f * K + kk];
                conv_out[f * L + l] = sum > 0 ? sum : 0;
            }
        }
        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int l = 0; l < L; l++) sum += conv_out[f * L + l];
            pool[f] = sum / L;
        }
        // linear
        for (int c = 0; c < 2; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * fc_w[c * F + f];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```