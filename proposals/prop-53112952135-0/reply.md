```hypothesis
Family: anomcnn (1D CNN with global max pooling for anomaly detection in sinusoidal windows).
Why: The anomalies (spike, level shift, frequency change) create local or global patterns in the 64-sample quantized sinusoids. A small 1D CNN with a few filters can learn to detect these patterns efficiently. Global max pooling provides translation invariance for spikes, while the linear layer combines filter responses for classification. This architecture has very few parameters (~130) and low inference cost (≈5k multiply-adds per item), likely beating label-linear's 0.9695 accuracy at lower cost.
Failure indication: If dev accuracy is ≤0.9695 or instructions per item exceed label-linear's, the CNN offers no advantage.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed architecture hyperparameters
F = 16          # number of filters
K = 5           # kernel size
C = 2           # classes (from card)
BATCH = 64
L2 = 1e-4
SEED = 1

# Grid search over learning rate and epochs
LR_CANDIDATES = [0.001, 0.003]
EPOCHS_CANDIDATES = [30, 50]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    return (X.astype(np.float32) - mean) / std

def conv1d_valid(x, w, b):
    # x: (B, L), w: (F, K), b: (F) -> (B, L-K+1, F)
    B, L = x.shape
    F, K = w.shape
    windows = np.lib.stride_tricks.sliding_window_view(x, K, axis=1)  # (B, L-K+1, K)
    out = np.einsum('bij,fj->bif', windows, w) + b  # (B, L-K+1, F)
    return out

def relu(x):
    return np.maximum(x, 0)

def max_pool1d(x):
    # x: (B, L, F) -> (B, F) and argmax indices (B, F)
    max_vals = np.max(x, axis=1)
    argmax_idx = np.argmax(x, axis=1)
    return max_vals, argmax_idx

def linear(x, w, b):
    # x: (B, F), w: (F, C), b: (C) -> (B, C)
    return x @ w + b

def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(len(y)), y] -= 1.0
    grad /= len(y)
    return loss, grad

def init_params(rng, F, K, C):
    conv_w = rng.normal(0, math.sqrt(2.0 / (K * 1)), size=(F, K)).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    fc_w = rng.normal(0, math.sqrt(6.0 / (F + C)), size=(F, C)).astype(np.float32)
    fc_b = np.zeros(C, dtype=np.float32)
    return conv_w, conv_b, fc_w, fc_b

def forward(X, params):
    conv_w, conv_b, fc_w, fc_b = params
    h = conv1d_valid(X, conv_w, conv_b)
    a = relu(h)
    p, _ = max_pool1d(a)
    logits = linear(p, fc_w, fc_b)
    return logits, (h, a, p)

def backward(X, y, params, cache, grad_logits):
    conv_w, conv_b, fc_w, fc_b = params
    h, a, p = cache
    B, L = X.shape
    F, K = conv_w.shape
    _, C = fc_w.shape

    grad_fc_w = p.T @ grad_logits
    grad_fc_b = grad_logits.sum(axis=0)

    grad_p = grad_logits @ fc_w.T
    _, argmax_idx = max_pool1d(a)
    grad_a = np.zeros_like(a)
    for b in range(B):
        for f in range(F):
            grad_a[b, argmax_idx[b, f], f] = grad_p[b, f]

    grad_h = grad_a * (h > 0)

    grad_conv_w = np.zeros_like(conv_w)
    grad_conv_b = np.zeros_like(conv_b)
    L_out = L - K + 1
    for f in range(F):
        grad_conv_b[f] = grad_h[:, :, f].sum()
        for k in range(K):
            grad_conv_w[f, k] = np.sum(grad_h[:, :, f] * X[:, k:k+L_out])

    grad_conv_w += L2 * conv_w
    grad_fc_w += L2 * fc_w

    return grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b

def train_epoch(X, y, params, rng, lr, adam_state, t):
    n = X.shape[0]
    order = rng.permutation(n)
    total_loss = 0.0
    for s in range(0, n, BATCH):
        idx = order[s:s+BATCH]
        xb, yb = X[idx], y[idx]
        logits, cache = forward(xb, params)
        loss, grad_logits = softmax_cross_entropy(logits, yb)
        total_loss += loss * len(yb)
        grads = backward(xb, yb, params, cache, grad_logits)
        t += 1
        for i, (p, gr) in enumerate(zip(params, grads)):
            m, v = adam_state[i]
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return total_loss / n, t

def evaluate(X, y, params):
    logits, _ = forward(X, params)
    preds = np.argmax(logits, axis=1)
    return (preds == y).mean()

def train_model(X_train, y_train, X_val, y_val, lr, epochs, rng_seed):
    rng = np.random.default_rng(rng_seed)
    params = init_params(rng, F, K, C)
    adam_state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_val_acc = 0.0
    best_params = None
    for epoch in range(epochs):
        loss, t = train_epoch(X_train, y_train, params, rng, lr, adam_state, t)
        val_acc = evaluate(X_val, y_val, params)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
    return best_params, best_val_acc

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C_card = card["classes"]
    assert d == 64 and C_card == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    n = X_bytes.shape[0]
    split = int(0.8 * n)
    idx = np.arange(n)
    train_idx, val_idx = idx[:split], idx[split:]

    mean = X_bytes[train_idx].mean()
    std = X_bytes[train_idx].std() or 1.0
    X_norm = normalize(X_bytes, mean, std)

    X_train, y_train = X_norm[train_idx], y[train_idx]
    X_val, y_val = X_norm[val_idx], y[val_idx]

    best_config = None
    best_val_acc = -1.0
    best_params = None

    for lr in LR_CANDIDATES:
        for epochs in EPOCHS_CANDIDATES:
            params, val_acc = train_model(X_train, y_train, X_val, y_val, lr, epochs, SEED)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_config = (lr, epochs)
                best_params = params

    lr, epochs = best_config
    rng = np.random.default_rng(SEED)
    params = init_params(rng, F, K, C)
    adam_state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(epochs):
        loss, t = train_epoch(X_norm, y, params, rng, lr, adam_state, t)

    conv_w, conv_b, fc_w, fc_b = params

    magic = 0x414E4F4D  # "ANOM"
    header = struct.pack("<5iff", magic, d, C_card, F, K, mean, std)
    conv_w_bytes = conv_w.astype("<f4").tobytes()
    conv_b_bytes = conv_b.astype("<f4").tobytes()
    fc_w_bytes = fc_w.astype("<f4").tobytes()
    fc_b_bytes = fc_b.astype("<f4").tobytes()
    out = header + conv_w_bytes + conv_b_bytes + fc_w_bytes + fc_b_bytes
    open(sys.argv[4], "wb").write(out)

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
    if (nw < 24) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x414E4F4D) { fprintf(stderr, "bad weights: magic mismatch\n"); return 3; }
    int32_t d = *(int32_t*)(wb + 4);
    int32_t C = *(int32_t*)(wb + 8);
    int32_t F = *(int32_t*)(wb + 12);
    int32_t K = *(int32_t*)(wb + 16);
    float mean = *(float*)(wb + 20);
    float std = *(float*)(wb + 24);
    if (d != 64 || C != 2 || F != 16 || K != 5) {
        fprintf(stderr, "bad weights: unexpected dimensions\n"); return 3;
    }
    size_t expected = 24 + (size_t)F * K * 4 + (size_t)F * 4 + (size_t)F * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) {
        fprintf(stderr, "bad weights: size mismatch (got %ld, expected %zu)\n", nw, expected); return 3;
    }
    float *conv_w = (float*)(wb + 24);
    float *conv_b = conv_w + F * K;
    float *fc_w = conv_b + F;
    float *fc_b = fc_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_buf = malloc(d * sizeof(float));
    float *conv_out = malloc((d - K + 1) * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            in_buf[j] = (xi[j] - mean) / std;
        }
        int L_out = d - K + 1;
        for (int f = 0; f < F; f++) {
            float bias = conv_b[f];
            for (int p = 0; p < L_out; p++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) {
                    sum += in_buf[p + kk] * conv_w[f * K + kk];
                }
                conv_out[p * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }
        for (int f = 0; f < F; f++) {
            float maxv = conv_out[f];
            for (int p = 1; p < L_out; p++) {
                float v = conv_out[p * F + f];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv;
        }
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) {
                sum += pool_out[f] * fc_w[f * C + c];
            }
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```