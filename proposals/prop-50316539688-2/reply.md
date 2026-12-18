```hypothesis
Family: label-mlp32 (MLP with one hidden layer, hidden size chosen by validation).
Why: Anomalies are non-linear temporal patterns; a small MLP on normalized time-series captures interactions that linear models miss.
The model uses per-position z-scoring, ReLU hidden layer, and Adam training with L2. Validation on last 20% of train selects hidden size (16/32/64), learning rate, and L2.
Failure: If dev accuracy does not exceed label-linear, or inference cost per item is significantly higher without accuracy gain.
```

```python
import json, math, struct, sys
import numpy as np

BASE_SEED = 12345

def records(path):
    data = open(path, "rb").read()
    out = []
    i = 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def train_mlp(X, y, H, lr, l2, epochs, batch_size, seed):
    n, d = X.shape
    C = 2
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0, math.sqrt(2.0/d), (d, H)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0/H), (H, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch_size):
            idx = order[s:s+batch_size]
            x = X[idx]
            yy = y[idx]
            h = x @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            probs /= len(yy)
            grad_W2 = h_relu.T @ probs + l2 * W2
            grad_b2 = probs.sum(axis=0)
            grad_h_relu = probs @ W2.T
            grad_h = grad_h_relu * (h > 0)
            grad_W1 = x.T @ grad_h + l2 * W1
            grad_b1 = grad_h.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            beta1, beta2 = 0.9, 0.999
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
    return params

def accuracy(X, y, params):
    W1, b1, W2, b2 = params
    h = X @ W1 + b1
    h_relu = np.maximum(h, 0)
    logits = h_relu @ W2 + b2
    preds = np.argmax(logits, axis=1)
    return (preds == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X_all.shape[1]
    C = card["classes"]
    n = X_all.shape[0]
    val_size = n // 5
    train_size = n - val_size
    X_train = X_all[:train_size].astype(np.float32)
    y_train = y_all[:train_size]
    X_val = X_all[train_size:].astype(np.float32)
    y_val = y_all[train_size:]
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0
    X_train_norm = (X_train - mean) / std
    X_val_norm = (X_val - mean) / std
    hidden_sizes = [16, 32, 64]
    lrs = [1e-3, 3e-3, 1e-2]
    l2s = [1e-4, 1e-3]
    epochs = 50
    batch_size = 64
    best_acc = -1
    best_params = None
    best_hyper = None
    for H in hidden_sizes:
        for lr in lrs:
            for l2 in l2s:
                trial_seed = BASE_SEED + H*1000 + int(lr*10000) + int(l2*10000)
                params = train_mlp(X_train_norm, y_train, H, lr, l2, epochs, batch_size, trial_seed)
                acc = accuracy(X_val_norm, y_val, params)
                if acc > best_acc:
                    best_acc = acc
                    best_params = params
                    best_hyper = (H, lr, l2)
    print(f"Best validation accuracy: {best_acc:.4f} with H={best_hyper[0]}, lr={best_hyper[1]}, l2={best_hyper[2]}", file=sys.stderr)
    X_all_norm = (X_all.astype(np.float32) - mean) / std
    final_seed = BASE_SEED + 99999
    final_params = train_mlp(X_all_norm, y_all, best_hyper[0], best_hyper[1], best_hyper[2], epochs, batch_size, final_seed)
    W1, b1, W2, b2 = final_params
    magic = 0x4D4C5031
    out = struct.pack("<4i", magic, d, best_hyper[0], C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x4D4C5031) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C != 2 || d != 64 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * (2L*d + (long)d*H + H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }
    const float *fptr = (const float *)(hd + 4);
    const float *mean = fptr; fptr += d;
    const float *std = fptr; fptr += d;
    const float *W1 = fptr; fptr += (long)d * H;
    const float *b1 = fptr; fptr += H;
    const float *W2 = fptr; fptr += (long)H * C;
    const float *b2 = fptr;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < H; j++) h[j] = b1[j];
        for (int i_in = 0; i_in < d; i_in++) {
            float val = (xi[i_in] - mean[i_in]) / std[i_in];
            for (int j = 0; j < H; j++) {
                h[j] += val * W1[(long)i_in * H + j];
            }
        }
        for (int j = 0; j < H; j++) if (h[j] < 0) h[j] = 0;
        for (int c = 0; c < C; c++) logits[c] = b2[c];
        for (int j = 0; j < H; j++) {
            for (int c = 0; c < C; c++) {
                logits[c] += h[j] * W2[(long)j * C + c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```