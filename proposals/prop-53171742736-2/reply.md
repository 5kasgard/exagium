```hypothesis
Family: label-cnn1d. A 1D CNN with 16 filters of kernel size 3, ReLU, global average pooling, and a linear classifier. The convolution captures local temporal patterns (spikes, level shifts, frequency changes) better than per-byte linear models. Fixed normalization of quantized bytes avoids learned embeddings. If dev accuracy does not exceed label-linear by >0.5%, the model is too simple for this task.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Uses last 20% of train.in as tuning split
to pick num_filters from {8,16,32}, then trains on all data.
Architecture: input (64) -> normalize -> conv1d (F filters, kernel=3, pad=1) -> ReLU
-> global avg pool -> linear (C=2). Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100,ceil(600000/n)).
Weights format: magic 0x434E4E31, int32 d,F,K,C; float32 conv_w[F*K], conv_b[F], lin_w[F*C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
KERNEL_SIZE = 3
FILTER_CHOICES = [8, 16, 32]
TUNE_EPOCHS = 10
TUNE_SAMPLES = 60000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def normalize(X):
    # X: (n, d) uint8 -> (n, d) float32 in [-1, 1]
    return (X.astype(np.float32) - 127.5) / 127.5


def conv1d_forward(x, W, b):
    # x: (n, d), W: (F, K), b: (F) -> (n, d, F)
    n, d = x.shape
    F, K = W.shape
    pad = K // 2
    out = np.zeros((n, d, F), dtype=np.float32)
    for f in range(F):
        for t in range(d):
            val = b[f]
            for k in range(K):
                idx = t + k - pad
                if 0 <= idx < d:
                    val += x[:, idx] * W[f, k]
            out[:, t, f] = val
    return out


def pool_forward(x):
    # x: (n, d, F) -> (n, F)
    return x.mean(axis=1)


def linear_forward(x, W, b):
    # x: (n, F), W: (F, C), b: (C) -> (n, C)
    return x @ W + b


def softmax_cross_entropy(logits, y):
    # logits: (n, C), y: (n,) int
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    n = logits.shape[0]
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(n), y] -= 1.0
    grad /= n
    return loss, grad.astype(np.float32)


def train_model(X, y, F, epochs, rng, lr=LR, l2=L2, batch=BATCH):
    n, d = X.shape
    C = 2
    K = KERNEL_SIZE
    # init
    scale = math.sqrt(6.0 / (K + F))
    W_conv = (rng.uniform(-1, 1, (F, K)) * scale).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    scale2 = math.sqrt(6.0 / (F + C))
    W_lin = (rng.uniform(-1, 1, (F, C)) * scale2).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            x, yy = X[idx], y[idx]
            # forward
            h = conv1d_forward(x, W_conv, b_conv)
            h = np.maximum(h, 0)
            p = pool_forward(h)
            logits = linear_forward(p, W_lin, b_lin)
            loss, g = softmax_cross_entropy(logits, yy)
            # backward
            g_lin_w = p.T @ g + l2 * W_lin
            g_lin_b = g.sum(0)
            g_pool = g @ W_lin.T
            g_relu = g_pool[:, None, :] * (h > 0)
            # conv gradients
            g_conv_w = np.zeros_like(W_conv)
            g_conv_b = np.zeros_like(b_conv)
            for f in range(F):
                g_conv_b[f] = g_relu[:, :, f].sum()
                for k in range(K):
                    pad = K // 2
                    idx_t = np.arange(d) + k - pad
                    valid = (idx_t >= 0) & (idx_t < d)
                    if valid.any():
                        g_conv_w[f, k] = (x[:, idx_t[valid]] * g_relu[np.arange(batch)[:, None], idx_t[valid], f]).sum()
            g_conv_w += l2 * W_conv
            grads = [g_conv_w, g_conv_b, g_lin_w, g_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params


def evaluate(X, y, params):
    W_conv, b_conv, W_lin, b_lin = params
    h = conv1d_forward(X, W_conv, b_conv)
    h = np.maximum(h, 0)
    p = pool_forward(h)
    logits = linear_forward(p, W_lin, b_lin)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    C = card["classes"]
    X = normalize(X_bytes)

    # tuning split: last 20%
    split = int(0.8 * n)
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_F, best_acc = FILTER_CHOICES[0], -1.0
    tune_epochs = min(TUNE_EPOCHS, math.ceil(TUNE_SAMPLES / len(X_tr)))
    for F in FILTER_CHOICES:
        params = train_model(X_tr, y_tr, F, tune_epochs, rng)
        acc = evaluate(X_val, y_val, params)
        if acc > best_acc:
            best_acc, best_F = acc, F

    # final training on all data
    final_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    params = train_model(X, y, best_F, final_epochs, rng)

    # write weights
    W_conv, b_conv, W_lin, b_lin = params
    F, K = W_conv.shape
    magic = 0x434E4E31  # 'CNN1' little-endian
    header = struct.pack("<5i", magic, d, F, K, C)
    body = (W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_lin.astype("<f4").tobytes() +
            b_lin.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0/1).
 * Weights format: magic 0x434E4E31, int32 d,F,K,C; float32 conv_w[F*K], conv_b[F], lin_w[F*C], lin_b[C]. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (C != 2 || K != 3 || d != 64) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * ((long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *conv_w = (const float *)(hd + 5);
    const float *conv_b = conv_w + (long)F * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_f = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize to [-1,1]
        for (int j = 0; j < d; j++) in_f[j] = (xi[j] - 127.5f) / 127.5f;
        // conv1d with padding=1 (K=3)
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float val = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1;
                    if (idx >= 0 && idx < d) val += in_f[idx] * conv_w[f * K + kk];
                }
                conv_out[t * F + f] = val > 0.0f ? val : 0.0f; // ReLU
            }
        }
        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[t * F + f];
            pool_out[f] = sum / d;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float val = lin_b[c];
            for (int f = 0; f < F; f++) val += pool_out[f] * lin_w[f * C + c];
            logits[c] = val;
        }
        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```