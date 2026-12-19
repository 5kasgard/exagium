```hypothesis
A tiny 1D CNN with global max pooling (4-8 filters, kernel 3-7) captures local anomaly patterns (spikes, frequency shifts) better than per-position linear models, while using <100 parameters. Hyperparameters chosen on the tuning split (last 20% of train). If dev accuracy does not exceed label-linear by ≥0.5%, the inductive bias is mismatched.
```

```python
import json, struct, sys, os
import numpy as np

os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

SEED = 12345
RNG = np.random.default_rng(SEED)

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def normalize(X, mean, std):
    return (X.astype(np.float32) - mean) / std

def conv1d(x, W, b):
    L = x.shape[0]
    F, K = W.shape
    out = np.zeros((F, L - K + 1), dtype=np.float32)
    for f in range(F):
        for i in range(L - K + 1):
            out[f, i] = np.dot(x[i:i+K], W[f]) + b[f]
    return out

def train_model(X, y, n_filters, kernel_size, lr, epochs, batch_size):
    n, d = X.shape
    C = 2
    W_conv = RNG.normal(0, np.sqrt(2.0 / kernel_size), (n_filters, kernel_size)).astype(np.float32)
    b_conv = np.zeros(n_filters, np.float32)
    W_lin = RNG.normal(0, np.sqrt(2.0 / n_filters), (n_filters, C)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_lin, b_lin]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    for epoch in range(epochs):
        idx = RNG.permutation(n)
        for s in range(0, n, batch_size):
            batch_idx = idx[s:s+batch_size]
            x_batch = X[batch_idx]
            y_batch = y[batch_idx]
            conv_out = np.zeros((len(batch_idx), n_filters, d - kernel_size + 1), np.float32)
            for i, x in enumerate(x_batch):
                conv_out[i] = conv1d(x, W_conv, b_conv)
            pool_out = np.max(conv_out, axis=2)
            logits = pool_out @ W_lin + b_lin
            probs = np.exp(logits - logits.max(axis=1, keepdims=True))
            probs /= probs.sum(axis=1, keepdims=True)
            probs[np.arange(len(y_batch)), y_batch] -= 1.0
            probs /= len(y_batch)
            grad_W_lin = pool_out.T @ probs
            grad_b_lin = probs.sum(axis=0)
            grad_pool = probs @ W_lin.T
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for i in range(len(batch_idx)):
                x = x_batch[i]
                for f in range(n_filters):
                    max_pos = np.argmax(conv_out[i, f])
                    grad = grad_pool[i, f]
                    grad_W_conv[f] += grad * x[max_pos:max_pos+kernel_size]
                    grad_b_conv[f] += grad
            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for j, (p, gr) in enumerate(zip(params, grads)):
                m[j] = beta1 * m[j] + (1 - beta1) * gr
                v[j] = beta2 * v[j] + (1 - beta2) * (gr * gr)
                m_hat = m[j] / (1 - beta1 ** t)
                v_hat = v[j] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + eps)
    return params

def accuracy(logits, y):
    return (np.argmax(logits, axis=1) == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    val_size = n // 5
    train_size = n - val_size
    X_train, X_val = X[:train_size], X[train_size:]
    y_train, y_val = y[:train_size], y[train_size:]
    mean = X_train.mean().astype(np.float32)
    std = X_train.std().astype(np.float32)
    if std == 0: std = 1.0
    X_train_n = normalize(X_train, mean, std)
    X_val_n = normalize(X_val, mean, std)
    best_acc = -1
    best_params = None
    best_hp = None
    for n_filters in [4, 8]:
        for kernel_size in [3, 5, 7]:
            for lr in [1e-3, 3e-3]:
                for epochs in [20, 50]:
                    print(f"Trying n_filters={n_filters}, kernel_size={kernel_size}, lr={lr}, epochs={epochs}", file=sys.stderr)
                    params = train_model(X_train_n, y_train, n_filters, kernel_size, lr, epochs, batch_size=64)
                    W_conv, b_conv, W_lin, b_lin = params
                    conv_out = np.zeros((val_size, n_filters, 64 - kernel_size + 1), np.float32)
                    for i in range(val_size):
                        conv_out[i] = conv1d(X_val_n[i], W_conv, b_conv)
                    pool_out = np.max(conv_out, axis=2)
                    logits = pool_out @ W_lin + b_lin
                    acc = accuracy(logits, y_val)
                    print(f"  val acc={acc:.4f}", file=sys.stderr)
                    if acc > best_acc:
                        best_acc = acc
                        best_params = params
                        best_hp = (n_filters, kernel_size, lr, epochs)
    print(f"Best hp: {best_hp}, val acc={best_acc:.4f}", file=sys.stderr)
    n_filters, kernel_size, lr, epochs = best_hp
    mean_full = X.mean().astype(np.float32)
    std_full = X.std().astype(np.float32)
    if std_full == 0: std_full = 1.0
    X_full_n = normalize(X, mean_full, std_full)
    final_params = train_model(X_full_n, y, n_filters, kernel_size, lr, epochs, batch_size=64)
    W_conv, b_conv, W_lin, b_lin = final_params
    magic = 0x434E4E31
    d = 64
    C = 2
    out = struct.pack("<5i", magic, d, n_filters, kernel_size, C)
    out += struct.pack("<2f", mean_full, std_full)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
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
    if (nw < 28) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], n_filters = hd[2], kernel_size = hd[3], C = hd[4];
    if (d != 64 || C != 2 || n_filters <= 0 || kernel_size <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    float *fptr = (float *)(hd + 5);
    float mean = fptr[0], std = fptr[1];
    float *W_conv = fptr + 2;
    float *b_conv = W_conv + (long)n_filters * kernel_size;
    float *W_lin = b_conv + n_filters;
    float *b_lin = W_lin + (long)n_filters * C;
    long expected = 28 + 4L * ((long)n_filters * kernel_size + n_filters + (long)n_filters * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_f = malloc(d * sizeof(float));
    float *conv_max = malloc(n_filters * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) in_f[j] = (xi[j] - mean) / std;
        for (int f = 0; f < n_filters; f++) {
            float maxv = -1e30f;
            for (int t = 0; t <= d - kernel_size; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < kernel_size; kk++) sum += in_f[t + kk] * W_conv[(long)f * kernel_size + kk];
                if (sum > maxv) maxv = sum;
            }
            conv_max[f] = maxv;
        }
        float logits[2] = {b_lin[0], b_lin[1]};
        for (int f = 0; f < n_filters; f++) {
            logits[0] += conv_max[f] * W_lin[(long)f * C + 0];
            logits[1] += conv_max[f] * W_lin[(long)f * C + 1];
        }
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```