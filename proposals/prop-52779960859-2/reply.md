```hypothesis
Family: label-tinycnn. A tiny 1D CNN with per-position z-scoring, one convolutional layer (F filters, kernel K), ReLU, global max pooling, and a linear head. The anomalies (spikes, level shifts, frequency changes) are local or global temporal patterns that a linear per-byte model cannot capture well; a small convolution can detect them with minimal parameters. Hyperparameters (F in {4,8,16}, K in {3,5,7}) are chosen on the tuning split (last 20% of train.in). If dev accuracy does not beat label-linear by ≥0.5%, the hypothesis fails.
```
```python
import json, math, struct, sys, os
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np

F_CHOICES = [4, 8, 16]
K_CHOICES = [3, 5, 7]
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 10

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    return (X - mean) / std

def init_params(F, K, C, rng):
    conv_w = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    lin_w = rng.normal(0, math.sqrt(2.0 / F), size=(C, F)).astype(np.float32)
    lin_b = np.zeros(C, dtype=np.float32)
    return conv_w, conv_b, lin_w, lin_b

def conv1d(X, W, b):
    N, d = X.shape
    F, K = W.shape
    pad = (K - 1) // 2
    out = np.zeros((N, d, F), dtype=np.float32)
    for f in range(F):
        for k in range(K):
            idx = np.arange(d) - pad + k
            valid = (idx >= 0) & (idx < d)
            out[:, valid, f] += X[:, idx[valid]] * W[f, k]
        out[:, :, f] += b[f]
    return out

def relu(x):
    return np.maximum(x, 0)

def global_max_pool(x):
    return np.max(x, axis=1)

def linear(x, W, b):
    return x @ W.T + b

def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(len(y)), y] -= 1.0
    grad /= len(y)
    return loss, grad

def backward(grad_logits, pool_out, conv_out, X, conv_w, conv_b, lin_w, lin_b):
    N, d = X.shape
    F, K = conv_w.shape
    C = lin_w.shape[0]
    pad = (K - 1) // 2

    grad_lin_w = grad_logits.T @ pool_out
    grad_lin_b = grad_logits.sum(axis=0)
    grad_pool = grad_logits @ lin_w

    max_indices = np.argmax(conv_out, axis=1)
    grad_conv_out = np.zeros_like(conv_out)
    for n in range(N):
        for f in range(F):
            grad_conv_out[n, max_indices[n, f], f] = grad_pool[n, f]

    grad_conv_out = grad_conv_out * (conv_out > 0)

    grad_conv_w = np.zeros_like(conv_w)
    grad_conv_b = np.zeros_like(conv_b)
    for f in range(F):
        for k in range(K):
            idx = np.arange(d) - pad + k
            valid = (idx >= 0) & (idx < d)
            grad_conv_w[f, k] = np.sum(grad_conv_out[:, valid, f] * X[:, idx[valid]])
        grad_conv_b[f] = np.sum(grad_conv_out[:, :, f])

    return grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b

def train_model(X_train, y_train, X_val, y_val, F, K, C, rng):
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    X_train_n = normalize(X_train, mean, std)
    X_val_n = normalize(X_val, mean, std)

    conv_w, conv_b, lin_w, lin_b = init_params(F, K, C, rng)
    params = [conv_w, conv_b, lin_w, lin_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_val_acc = 0
    best_params = None
    patience = 0
    n_train = X_train_n.shape[0]

    for epoch in range(MAX_EPOCHS):
        perm = rng.permutation(n_train)
        for start in range(0, n_train, BATCH):
            idx = perm[start:start+BATCH]
            X_batch = X_train_n[idx]
            y_batch = y_train[idx]

            conv_out = conv1d(X_batch, conv_w, conv_b)
            relu_out = relu(conv_out)
            pool_out = global_max_pool(relu_out)
            logits = linear(pool_out, lin_w, lin_b)

            loss, grad_logits = softmax_cross_entropy(logits, y_batch)

            g_conv_w, g_conv_b, g_lin_w, g_lin_b = backward(grad_logits, pool_out, relu_out, X_batch, conv_w, conv_b, lin_w, lin_b)
            g_conv_w += L2 * conv_w
            g_lin_w += L2 * lin_w

            grads = [g_conv_w, g_conv_b, g_lin_w, g_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        conv_out_val = conv1d(X_val_n, conv_w, conv_b)
        relu_out_val = relu(conv_out_val)
        pool_out_val = global_max_pool(relu_out_val)
        logits_val = linear(pool_out_val, lin_w, lin_b)
        preds = np.argmax(logits_val, axis=1)
        val_acc = (preds == y_val).mean()

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            patience = 0
        else:
            patience += 1
            if patience >= PATIENCE:
                break

    if best_params is not None:
        conv_w, conv_b, lin_w, lin_b = best_params

    return mean, std, conv_w, conv_b, lin_w, lin_b, best_val_acc

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]

    rng = np.random.default_rng(SEED)
    n = X.shape[0]
    split = int(0.8 * n)
    X_tune_train, X_tune_val = X[:split], X[split:]
    y_tune_train, y_tune_val = y[:split], y[split:]

    best_acc = -1
    best_hyper = None
    best_model = None

    for F in F_CHOICES:
        for K in K_CHOICES:
            mean, std, conv_w, conv_b, lin_w, lin_b, val_acc = train_model(
                X_tune_train, y_tune_train, X_tune_val, y_tune_val, F, K, C, rng
            )
            if val_acc > best_acc:
                best_acc = val_acc
                best_hyper = (F, K)
                best_model = (mean, std, conv_w, conv_b, lin_w, lin_b)

    F, K = best_hyper
    mean_full = X.mean(axis=0).astype(np.float32)
    std_full = X.std(axis=0).astype(np.float32)
    std_full[std_full == 0] = 1.0
    X_full_n = normalize(X, mean_full, std_full)

    rng_final = np.random.default_rng(SEED)
    conv_w, conv_b, lin_w, lin_b = init_params(F, K, C, rng_final)
    params = [conv_w, conv_b, lin_w, lin_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    n_full = X_full_n.shape[0]

    for epoch in range(50):
        perm = rng_final.permutation(n_full)
        for start in range(0, n_full, BATCH):
            idx = perm[start:start+BATCH]
            X_batch = X_full_n[idx]
            y_batch = y[idx]

            conv_out = conv1d(X_batch, conv_w, conv_b)
            relu_out = relu(conv_out)
            pool_out = global_max_pool(relu_out)
            logits = linear(pool_out, lin_w, lin_b)

            loss, grad_logits = softmax_cross_entropy(logits, y_batch)

            g_conv_w, g_conv_b, g_lin_w, g_lin_b = backward(grad_logits, pool_out, relu_out, X_batch, conv_w, conv_b, lin_w, lin_b)
            g_conv_w += L2 * conv_w
            g_lin_w += L2 * lin_w

            grads = [g_conv_w, g_conv_b, g_lin_w, g_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    magic = 0x54494E59
    header = struct.pack("<5I", magic, d, F, K, C)
    out = header
    out += mean_full.astype("<f4").tobytes()
    out += std_full.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()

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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x54494E59) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || C != 2 || F <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 20 + 4L * (d + d + F * K + F + C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *mean = (float *)(wb + 20);
    float *std = mean + d;
    float *conv_w = std + d;
    float *conv_b = conv_w + F * K;
    float *lin_w = conv_b + F;
    float *lin_b = lin_w + C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pool_out = malloc(sizeof(float) * F);
    float *scores = malloc(sizeof(float) * C);

    int pad = (K - 1) / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float xnorm[64];
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mean[j]) / std[j];
        }

        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int i_pos = 0; i_pos < d; i_pos++) {
                float sum = conv_b[f];
                for (int k_idx = 0; k_idx < K; k_idx++) {
                    int idx = i_pos - pad + k_idx;
                    if (idx >= 0 && idx < d) {
                        sum += xnorm[idx] * conv_w[f * K + k_idx];
                    }
                }
                float relu = sum > 0 ? sum : 0;
                if (relu > max_val) max_val = relu;
            }
            pool_out[f] = max_val;
        }

        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) {
                sum += pool_out[f] * lin_w[c * F + f];
            }
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = c;
        }
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```