```hypothesis
Family: label-mlp32. A small MLP (64-32-2) on normalized byte inputs. Learns joint patterns across time steps, unlike per-position linear models. 32 hidden ReLU units capture spike, level-shift, and frequency-change anomalies. If dev accuracy ≤ label-linear, the task needs more capacity or temporal structure.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed architecture
HIDDEN_DIM = 32
SEED = 1
BATCH = 64
MAX_EPOCHS_TUNE = 30
MAX_EPOCHS_FULL = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def train_mlp(X, y, X_val, y_val, hidden_dim, lr, l2, epochs, batch, seed):
    rng = np.random.default_rng(seed)
    n, d = X.shape
    c = 2
    # Initialize weights
    W1 = (rng.uniform(-1, 1, (d, hidden_dim)) * math.sqrt(6.0 / d)).astype(np.float32)
    b1 = np.zeros(hidden_dim, np.float32)
    W2 = (rng.uniform(-1, 1, (hidden_dim, c)) * math.sqrt(6.0 / hidden_dim)).astype(np.float32)
    b2 = np.zeros(c, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    best_val_acc = 0.0
    best_params = None
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, batch):
            idx = order[s:s + batch]
            x = X[idx]
            yy = y[idx]
            # Forward
            h = x @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2
            # Softmax cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = probs / len(yy)
            # Backward
            grad_W2 = h_relu.T @ grad_logits + l2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_h_relu = grad_logits @ W2.T
            grad_h = grad_h_relu * (h > 0)
            grad_W1 = x.T @ grad_h + l2 * W1
            grad_b1 = grad_h.sum(axis=0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            # Adam update
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # Validation accuracy
        if X_val is not None:
            h_val = X_val @ W1 + b1
            h_val_relu = np.maximum(h_val, 0)
            logits_val = h_val_relu @ W2 + b2
            preds = logits_val.argmax(axis=1)
            val_acc = (preds == y_val).mean()
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_params = [p.copy() for p in params]
    if best_params is not None:
        params = best_params
    return params, best_val_acc

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    # Normalize to [0,1]
    X = X.astype(np.float32) / 255.0
    n = X.shape[0]
    tune_size = int(0.2 * n)
    X_train, X_tune = X[:-tune_size], X[-tune_size:]
    y_train, y_tune = y[:-tune_size], y[-tune_size:]
    
    # Grid search
    best_config = None
    best_val_acc = -1
    best_params = None
    for lr in [1e-3, 3e-3, 1e-2]:
        for l2 in [1e-4, 1e-3]:
            params, val_acc = train_mlp(X_train, y_train, X_tune, y_tune, HIDDEN_DIM, lr, l2, MAX_EPOCHS_TUNE, BATCH, SEED)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_config = (lr, l2)
                best_params = params
    print(f"Best config: lr={best_config[0]}, l2={best_config[1]}, val_acc={best_val_acc:.4f}", file=sys.stderr)
    
    # Retrain on all data
    final_params, _ = train_mlp(X, y, None, None, HIDDEN_DIM, best_config[0], best_config[1], MAX_EPOCHS_FULL, BATCH, SEED)
    W1, b1, W2, b2 = final_params
    
    # Save weights
    # Magic: 0x4D4C5031 ("MLP1")
    magic = 0x4D4C5031
    d = X.shape[1]
    h = HIDDEN_DIM
    c = 2
    out = struct.pack("<4i", magic, d, h, c)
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
    if (nw < 16 || hd[0] != 0x4D4C5031) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], h = hd[2], c = hd[3];
    if (c != 2 || d != 64 || h != 32) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    // Expected weight size: 4*4 + d*h + h + h*c + c floats
    long expected = 16 + 4L * ( (long)d * h + h + (long)h * c + c );
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W1 = (const float *)(hd + 4);
    const float *b1 = W1 + (long)d * h;
    const float *W2 = b1 + h;
    const float *b2 = W2 + (long)h * c;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * h);
    float *logits = malloc(sizeof(float) * c);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize input to [0,1] (divide by 255)
        // Compute hidden = ReLU(x @ W1 + b1)
        for (int j = 0; j < h; j++) {
            float sum = b1[j];
            for (int i_in = 0; i_in < d; i_in++) {
                sum += (xi[i_in] / 255.0f) * W1[(long)i_in * h + j];
            }
            hidden[j] = sum > 0.0f ? sum : 0.0f;
        }
        // Compute logits = hidden @ W2 + b2
        for (int j = 0; j < c; j++) {
            float sum = b2[j];
            for (int i_h = 0; i_h < h; i_h++) {
                sum += hidden[i_h] * W2[(long)i_h * c + j];
            }
            logits[j] = sum;
        }
        // Argmax
        unsigned char best = 0;
        for (int j = 1; j < c; j++) if (logits[j] > logits[best]) best = (unsigned char)j;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```