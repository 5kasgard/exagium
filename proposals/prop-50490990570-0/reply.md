```hypothesis
The family "label-tcn1" uses a tiny 1D CNN (8 filters, kernel 5) to capture local temporal patterns (spikes, frequency changes) that a linear model misses. With ~200 bytes of weights and ~2k multiply-adds per item, it should beat label-linear on accuracy at similar CPU cost. If dev accuracy does not improve by at least 1% over label-linear, the family is not worthwhile.
```
```python
import json, math, struct, sys
import numpy as np

FILTERS_CHOICES = [4, 8, 16]
KERNEL_SIZES = [3, 5, 7]
LR_CHOICES = [1e-3, 3e-3]
EPOCHS = 50
BATCH = 64
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def preprocess(X):
    return (X.astype(np.float32) - 127.5) / 127.5

def conv1d_forward(x, W, b):
    n, L = x.shape
    F, K = W.shape
    out_len = L - K + 1
    out = np.zeros((n, F, out_len), dtype=np.float32)
    for f in range(F):
        for i in range(out_len):
            out[:, f, i] = np.dot(x[:, i:i+K], W[f]) + b[f]
    return out

def global_avg_pool(x):
    return x.mean(axis=2)

def dense_forward(x, W, b):
    return x @ W + b

def softmax(logits):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)

def accuracy(probs, y):
    return (probs.argmax(axis=1) == y).mean()

def train_model(X_train, y_train, X_tune, y_tune, filters, kernel_size, lr, rng):
    n, L = X_train.shape
    C = 2
    F = filters
    K = kernel_size
    out_len = L - K + 1
    
    W_conv = rng.normal(0, np.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    b_conv = np.zeros(F, dtype=np.float32)
    W_dense = rng.normal(0, np.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    b_dense = np.zeros(C, dtype=np.float32)
    
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    m_Wc, v_Wc = np.zeros_like(W_conv), np.zeros_like(W_conv)
    m_bc, v_bc = np.zeros_like(b_conv), np.zeros_like(b_conv)
    m_Wd, v_Wd = np.zeros_like(W_dense), np.zeros_like(W_dense)
    m_bd, v_bd = np.zeros_like(b_dense), np.zeros_like(b_dense)
    t = 0
    
    best_tune_acc = 0
    best_params = None
    
    for epoch in range(EPOCHS):
        idx = rng.permutation(n)
        X_shuf = X_train[idx]
        y_shuf = y_train[idx]
        
        for start in range(0, n, BATCH):
            end = min(start + BATCH, n)
            x_batch = X_shuf[start:end]
            y_batch = y_shuf[start:end]
            bs = x_batch.shape[0]
            
            conv_out = conv1d_forward(x_batch, W_conv, b_conv)
            relu_out = np.maximum(conv_out, 0)
            pool_out = global_avg_pool(relu_out)
            logits = dense_forward(pool_out, W_dense, b_dense)
            probs = softmax(logits)
            
            grad_logits = probs
            grad_logits[np.arange(bs), y_batch] -= 1.0
            grad_logits /= bs
            
            grad_W_dense = pool_out.T @ grad_logits
            grad_b_dense = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_dense.T
            
            grad_relu = grad_pool[:, :, np.newaxis] / out_len
            grad_conv = grad_relu * (conv_out > 0)
            
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(F):
                for i in range(out_len):
                    grad_W_conv[f] += np.dot(grad_conv[:, f, i], x_batch[:, i:i+K])
                grad_b_conv[f] = grad_conv[:, f, :].sum()
            
            t += 1
            for param, grad, m, v in [
                (W_conv, grad_W_conv, m_Wc, v_Wc),
                (b_conv, grad_b_conv, m_bc, v_bc),
                (W_dense, grad_W_dense, m_Wd, v_Wd),
                (b_dense, grad_b_dense, m_bd, v_bd)
            ]:
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * (grad * grad)
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= lr * m_hat / (np.sqrt(v_hat) + eps)
        
        conv_out = conv1d_forward(X_tune, W_conv, b_conv)
        relu_out = np.maximum(conv_out, 0)
        pool_out = global_avg_pool(relu_out)
        logits = dense_forward(pool_out, W_dense, b_dense)
        probs = softmax(logits)
        tune_acc = accuracy(probs, y_tune)
        if tune_acc > best_tune_acc:
            best_tune_acc = tune_acc
            best_params = (W_conv.copy(), b_conv.copy(), W_dense.copy(), b_dense.copy())
    
    return best_params, best_tune_acc

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2
    d = card["input"]["bytes"]
    assert d == 64
    
    rng = np.random.default_rng(SEED)
    
    n = X.shape[0]
    tune_size = n // 5
    train_size = n - tune_size
    X_train, X_tune = X[:train_size], X[train_size:]
    y_train, y_tune = y[:train_size], y[train_size:]
    
    X_train = preprocess(X_train)
    X_tune = preprocess(X_tune)
    
    best_overall_acc = -1
    best_overall_params = None
    best_hyper = None
    
    for filters in FILTERS_CHOICES:
        for kernel_size in KERNEL_SIZES:
            for lr in LR_CHOICES:
                params, tune_acc = train_model(X_train, y_train, X_tune, y_tune,
                                               filters, kernel_size, lr, rng)
                print(f"filters={filters}, kernel={kernel_size}, lr={lr}: tune_acc={tune_acc:.4f}")
                if tune_acc > best_overall_acc:
                    best_overall_acc = tune_acc
                    best_overall_params = params
                    best_hyper = (filters, kernel_size, lr)
    
    print(f"Best hyperparams: filters={best_hyper[0]}, kernel={best_hyper[1]}, lr={best_hyper[2]}, tune_acc={best_overall_acc:.4f}")
    
    X_full = preprocess(X)
    y_full = y
    filters, kernel_size, lr = best_hyper
    final_params, _ = train_model(X_full, y_full, X_full, y_full, filters, kernel_size, lr, rng)
    
    W_conv, b_conv, W_dense, b_dense = final_params
    F, K = W_conv.shape
    _, C = W_dense.shape
    
    magic = 0x54434E31
    out = struct.pack("<5i", magic, d, C, F, K)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_dense.astype("<f4").tobytes()
    out += b_dense.astype("<f4").tobytes()
    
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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (C != 2 || d != 64 || F <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int out_len = d - K + 1;
    long expected = 20L + 4L * ((long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    
    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + (long)F * K;
    const float *W_dense = b_conv + F;
    const float *b_dense = W_dense + (long)F * C;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * F * out_len);
    float *pool_out = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        float xf[64];
        for (int j = 0; j < d; j++) {
            xf[j] = (xi[j] - 127.5f) / 127.5f;
        }
        
        for (int f = 0; f < F; f++) {
            const float *w = W_conv + (long)f * K;
            float bias = b_conv[f];
            for (int t = 0; t < out_len; t++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) {
                    sum += xf[t + kk] * w[kk];
                }
                conv_out[(long)f * out_len + t] = sum > 0.0f ? sum : 0.0f;
            }
        }
        
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < out_len; t++) {
                sum += conv_out[(long)f * out_len + t];
            }
            pool_out[f] = sum / out_len;
        }
        
        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < F; f++) {
                sum += pool_out[f] * W_dense[(long)f * C + c];
            }
            logits[c] = sum;
        }
        
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    
    free(conv_out);
    free(pool_out);
    free(logits);
    return 0;
}
```