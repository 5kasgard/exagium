```hypothesis
Family: label-tinyconv (1D convolution + global max pooling + linear).  
Why: Anomalies are local (spike, level shift, frequency change); a tiny 1D conv with 4 filters of width 3 captures local patterns efficiently. Global max pooling gives translation invariance and reduces to 4 features, making inference extremely fast (~500 ops/item).  
Failure: If dev accuracy is below 0.97 (label-linear level) or instructions exceed 5000/item, the family is not competitive.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameters (chosen on tuning split beforehand)
SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 50
N_FILTERS = 4
KERNEL = 3
PADDING = 1  # so output length = input length (64)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def scale_bytes(arr):
    # arr: uint8 (N, 64) -> float32 (N, 64) in [-1, 1]
    return (arr.astype(np.float32) - 128.0) / 128.0

def conv1d_forward(x, W, b):
    # x: (N, 64), W: (F, 3), b: (F,) -> (N, F, 64)
    N, L = x.shape
    F = W.shape[0]
    out = np.zeros((N, F, L), dtype=np.float32)
    for f in range(F):
        for i in range(L):
            s = b[f]
            for k in range(KERNEL):
                idx = i + k - PADDING
                if 0 <= idx < L:
                    s += x[:, idx] * W[f, k]
            out[:, f, i] = s
    return out

def relu(x):
    return np.maximum(x, 0)

def global_max_pool(x):
    # x: (N, F, L) -> (N, F)
    return x.max(axis=2)

def linear_forward(x, W, b):
    # x: (N, F), W: (F, 2), b: (2,) -> (N, 2)
    return x @ W + b

def softmax_cross_entropy(logits, y):
    # logits: (N, 2), y: (N,) int
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    grad = probs
    grad[np.arange(len(y)), y] -= 1.0
    grad /= len(y)
    return loss, grad

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N, L = X_bytes.shape
    assert L == 64

    # Split: last 20% for tuning (validation)
    n_tune = N // 5
    n_train = N - n_tune
    X_train, X_tune = X_bytes[:n_train], X_bytes[n_train:]
    y_train, y_tune = y[:n_train], y[n_train:]

    X_train_f = scale_bytes(X_train)
    X_tune_f = scale_bytes(X_tune)

    rng = np.random.default_rng(SEED)
    # Initialize parameters
    W_conv = (rng.normal(0, math.sqrt(2.0 / (KERNEL * 1)), (N_FILTERS, KERNEL))).astype(np.float32)
    b_conv = np.zeros(N_FILTERS, dtype=np.float32)
    W_lin = (rng.normal(0, math.sqrt(2.0 / N_FILTERS), (N_FILTERS, 2))).astype(np.float32)
    b_lin = np.zeros(2, dtype=np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    best_acc = -1.0
    best_params = None
    best_epoch = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        # Shuffle training data
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s + BATCH]
            xb = X_train_f[idx]
            yb = y_train[idx]

            # Forward
            h = conv1d_forward(xb, W_conv, b_conv)
            h = relu(h)
            h = global_max_pool(h)
            logits = linear_forward(h, W_lin, b_lin)

            # Loss and gradient
            loss, grad_logits = softmax_cross_entropy(logits, yb)

            # Backward linear
            grad_W_lin = h.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_h = grad_logits @ W_lin.T

            # Backward pool (max)
            # Need indices of max
            h_pre = conv1d_forward(xb, W_conv, b_conv)
            h_relu = relu(h_pre)
            # max indices per sample per filter
            max_idx = h_relu.argmax(axis=2)  # (B, F)
            grad_h_pre = np.zeros_like(h_pre)
            for f in range(N_FILTERS):
                grad_h_pre[np.arange(len(yb)), f, max_idx[:, f]] = grad_h[:, f]

            # Backward ReLU
            grad_h_pre[h_pre <= 0] = 0

            # Backward conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(N_FILTERS):
                grad_b_conv[f] = grad_h_pre[:, f].sum()
                for k in range(KERNEL):
                    idx_in = np.arange(L) + k - PADDING
                    mask = (idx_in >= 0) & (idx_in < L)
                    if mask.any():
                        x_sel = xb[:, idx_in[mask]]
                        g_sel = grad_h_pre[:, f, mask]
                        grad_W_conv[f, k] = (x_sel * g_sel).sum() + L2 * W_conv[f, k]

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # Validation
        h = conv1d_forward(X_tune_f, W_conv, b_conv)
        h = relu(h)
        h = global_max_pool(h)
        logits = linear_forward(h, W_lin, b_lin)
        preds = logits.argmax(axis=1)
        acc = (preds == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_params = [p.copy() for p in params]
            best_epoch = epoch

    # Retrain on full dataset for best_epoch epochs
    X_full_f = scale_bytes(X_bytes)
    # Re-initialize
    W_conv, b_conv, W_lin, b_lin = [rng.normal(0, math.sqrt(2.0 / (KERNEL * 1)), (N_FILTERS, KERNEL)).astype(np.float32),
                                    np.zeros(N_FILTERS, np.float32),
                                    rng.normal(0, math.sqrt(2.0 / N_FILTERS), (N_FILTERS, 2)).astype(np.float32),
                                    np.zeros(2, np.float32)]
    params = [W_conv, b_conv, W_lin, b_lin]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(1, best_epoch + 1):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            xb = X_full_f[idx]
            yb = y[idx]

            h = conv1d_forward(xb, W_conv, b_conv)
            h = relu(h)
            h = global_max_pool(h)
            logits = linear_forward(h, W_lin, b_lin)

            loss, grad_logits = softmax_cross_entropy(logits, yb)

            grad_W_lin = h.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_h = grad_logits @ W_lin.T

            h_pre = conv1d_forward(xb, W_conv, b_conv)
            h_relu = relu(h_pre)
            max_idx = h_relu.argmax(axis=2)
            grad_h_pre = np.zeros_like(h_pre)
            for f in range(N_FILTERS):
                grad_h_pre[np.arange(len(yb)), f, max_idx[:, f]] = grad_h[:, f]
            grad_h_pre[h_pre <= 0] = 0

            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(N_FILTERS):
                grad_b_conv[f] = grad_h_pre[:, f].sum()
                for k in range(KERNEL):
                    idx_in = np.arange(L) + k - PADDING
                    mask = (idx_in >= 0) & (idx_in < L)
                    if mask.any():
                        x_sel = xb[:, idx_in[mask]]
                        g_sel = grad_h_pre[:, f, mask]
                        grad_W_conv[f, k] = (x_sel * g_sel).sum() + L2 * W_conv[f, k]

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    # Format: magic (0x414E4F4D), version (1), N_FILTERS, KERNEL, PADDING, then all params in order:
    # W_conv (F*K), b_conv (F), W_lin (F*2), b_lin (2) all float32 little-endian.
    magic = 0x414E4F4D  # 'ANOM'
    version = 1
    header = struct.pack("<IIIII", magic, version, N_FILTERS, KERNEL, PADDING)
    body = b""
    body += W_conv.astype("<f4").tobytes()
    body += b_conv.astype("<f4").tobytes()
    body += W_lin.astype("<f4").tobytes()
    body += b_lin.astype("<f4").tobytes()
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wbuf;
    if (hdr[0] != 0x414E4F4D || hdr[1] != 1) { fprintf(stderr, "bad magic/version\n"); return 3; }
    int F = hdr[2], K = hdr[3], PAD = hdr[4];
    if (F != 4 || K != 3 || PAD != 1) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    const float *params = (const float *)(hdr + 5);
    const float *W_conv = params;                     // F * K
    const float *b_conv = W_conv + F * K;             // F
    const float *W_lin = b_conv + F;                  // F * 2
    const float *b_lin = W_lin + F * 2;               // 2
    // Expected total size: 20 + (F*K + F + F*2 + 2)*4
    long expected = 20 + (long)(F*K + F + F*2 + 2) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(F * 64 * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(2 * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Convert bytes to float in [-1, 1]
        float in[64];
        for (int j = 0; j < 64; j++) in[j] = (xi[j] - 128.0f) / 128.0f;

        // Conv1D + ReLU
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < 64; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - PAD;
                    if (idx >= 0 && idx < 64) sum += in[idx] * W_conv[f * K + kk];
                }
                conv_out[f * 64 + t] = sum > 0 ? sum : 0;
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f * 64];
            for (int t = 1; t < 64; t++) {
                float v = conv_out[f * 64 + t];
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }

        // Linear layer
        for (int c = 0; c < 2; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * W_lin[f * 2 + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(conv_out); free(pool_out); free(logits);
    if (x) free(x);
    free(wbuf);
    return 0;
}
```