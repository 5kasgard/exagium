```hypothesis
Family: anocnn (1D CNN with global max pooling). The input windows are noisy sinusoids; a small convolutional layer can learn localized frequency/phase detectors, and max pooling gives shift invariance for anomalies that may appear at any position. This should surpass the linear baseline by capturing temporal structure. Failure: dev accuracy ≤ 0.975.
```

```python
import json, math, struct, sys
import numpy as np

F = 16          # number of filters
K = 5           # kernel size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, K):
    n, d = x.shape
    pad = (K - 1) // 2
    x_pad = np.pad(x, ((0,0), (pad, K-1-pad)), mode='constant')
    shape = (n, d, K)
    strides = (x_pad.strides[0], x_pad.strides[1], x_pad.strides[1])
    return np.lib.stride_tricks.as_strided(x_pad, shape=shape, strides=strides).reshape(-1, K)

def softmax_cross_entropy_grad(logits, y):
    batch = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    probs[np.arange(batch), y] -= 1.0
    return probs / batch

def evaluate(X, y, params):
    conv_weight, conv_bias, linear_weight, linear_bias = params
    n, d = X.shape
    x_col = im2col(X, K)
    conv_out = x_col @ conv_weight.T + conv_bias
    relu_out = np.maximum(conv_out, 0).reshape(-1, d, F)
    pool_out = relu_out.max(axis=1)
    logits = pool_out @ linear_weight + linear_bias
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    train_in = sys.argv[2]
    train_key = sys.argv[3]
    weights_out = sys.argv[4]
    X = np.frombuffer(b"".join(records(train_in)), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(train_key)], dtype=np.int64)
    d = X.shape[1]
    assert d == 64
    rng = np.random.default_rng(SEED)
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    X_norm = ((Xf - mean) / std).astype(np.float32)
    n = X_norm.shape[0]
    val_size = n // 5
    train_size = n - val_size
    X_train, y_train = X_norm[:train_size], y[:train_size]
    X_val, y_val = X_norm[train_size:], y[train_size:]
    C = 2
    # Train with early stopping on validation split
    best_val_acc = -1.0
    best_epoch = 0
    best_params = None
    conv_weight = rng.normal(0, np.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    conv_bias = np.zeros(F, dtype=np.float32)
    linear_weight = rng.normal(0, np.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    linear_bias = np.zeros(C, dtype=np.float32)
    params = [conv_weight, conv_bias, linear_weight, linear_bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(train_size)
        for s in range(0, train_size, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X_train[idx]
            y_batch = y_train[idx]
            x_col = im2col(x_batch, K)
            conv_out = x_col @ conv_weight.T + conv_bias
            relu_out = np.maximum(conv_out, 0).reshape(-1, d, F)
            pool_out = relu_out.max(axis=1)
            logits = pool_out @ linear_weight + linear_bias
            grad_logits = softmax_cross_entropy_grad(logits, y_batch)
            grad_linear_weight = pool_out.T @ grad_logits + L2 * linear_weight
            grad_linear_bias = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ linear_weight.T
            max_mask = (relu_out == pool_out[:, None, :])
            max_mask = max_mask / max_mask.sum(axis=1, keepdims=True)
            grad_relu = max_mask * grad_pool[:, None, :]
            grad_conv_out = grad_relu.reshape(-1, F)
            grad_conv_out[conv_out <= 0] = 0
            grad_conv_weight = x_col.T @ grad_conv_out + L2 * conv_weight
            grad_conv_bias = grad_conv_out.sum(axis=0)
            grads = [grad_conv_weight.T, grad_conv_bias, grad_linear_weight, grad_linear_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        val_acc = evaluate(X_val, y_val, params)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
    print(f"Best validation accuracy: {best_val_acc:.4f} at epoch {best_epoch}", file=sys.stderr)
    # Retrain on all data for best_epoch+1 epochs
    rng = np.random.default_rng(SEED)
    conv_weight = rng.normal(0, np.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    conv_bias = np.zeros(F, dtype=np.float32)
    linear_weight = rng.normal(0, np.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    linear_bias = np.zeros(C, dtype=np.float32)
    params = [conv_weight, conv_bias, linear_weight, linear_bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X_norm[idx]
            y_batch = y[idx]
            x_col = im2col(x_batch, K)
            conv_out = x_col @ conv_weight.T + conv_bias
            relu_out = np.maximum(conv_out, 0).reshape(-1, d, F)
            pool_out = relu_out.max(axis=1)
            logits = pool_out @ linear_weight + linear_bias
            grad_logits = softmax_cross_entropy_grad(logits, y_batch)
            grad_linear_weight = pool_out.T @ grad_logits + L2 * linear_weight
            grad_linear_bias = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ linear_weight.T
            max_mask = (relu_out == pool_out[:, None, :])
            max_mask = max_mask / max_mask.sum(axis=1, keepdims=True)
            grad_relu = max_mask * grad_pool[:, None, :]
            grad_conv_out = grad_relu.reshape(-1, F)
            grad_conv_out[conv_out <= 0] = 0
            grad_conv_weight = x_col.T @ grad_conv_out + L2 * conv_weight
            grad_conv_bias = grad_conv_out.sum(axis=0)
            grads = [grad_conv_weight.T, grad_conv_bias, grad_linear_weight, grad_linear_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
    conv_weight, conv_bias, linear_weight, linear_bias = params
    magic = 0x414E4F43  # "ANOC"
    out = struct.pack("<5i", magic, d, C, F, K)
    out += mean.astype(np.float32).tobytes()
    out += std.astype(np.float32).tobytes()
    out += conv_weight.astype(np.float32).tobytes()
    out += conv_bias.astype(np.float32).tobytes()
    out += linear_weight.astype(np.float32).tobytes()
    out += linear_bias.astype(np.float32).tobytes()
    open(weights_out, "wb").write(out)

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
    if (nw < 20) { fprintf(stderr, "bad weights size\n"); return 3; }
    int32_t magic, d, C, F, K;
    memcpy(&magic, wb, 4);
    memcpy(&d, wb + 4, 4);
    memcpy(&C, wb + 8, 4);
    memcpy(&F, wb + 12, 4);
    memcpy(&K, wb + 16, 4);
    if (magic != 0x414E4F43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    if (d != 64 || C != 2 || F != 16 || K != 5) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20 + (long)d * 4 * 2 + (long)F * K * 4 + (long)F * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    float *mean = (float *)(wb + 20);
    float *std = (float *)(wb + 20 + d * 4);
    float *conv_weight = (float *)(wb + 20 + 2 * d * 4);
    float *conv_bias = (float *)(wb + 20 + 2 * d * 4 + F * K * 4);
    float *linear_weight = (float *)(wb + 20 + 2 * d * 4 + F * K * 4 + F * 4);
    float *linear_bias = (float *)(wb + 20 + 2 * d * 4 + F * K * 4 + F * 4 + F * C * 4);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(d * sizeof(float));
    float *conv_out = malloc((long)d * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    int pad = (K - 1) / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];
        for (int f = 0; f < F; f++) {
            const float *w = conv_weight + (long)f * K;
            for (int t = 0; t < d; t++) {
                float sum = conv_bias[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - pad;
                    if (idx >= 0 && idx < d) sum += norm[idx] * w[kk];
                }
                conv_out[(long)t * F + f] = sum > 0 ? sum : 0;
            }
        }
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[(long)t * F + f];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv;
        }
        for (int c = 0; c < C; c++) {
            float sum = linear_bias[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * linear_weight[(long)f * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```