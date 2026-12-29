```hypothesis
Family: label-conv1d – a tiny 1D CNN (8 filters, kernel 5, global max-pool, linear head).  
Why: anomalies are local temporal patterns (spike, level shift, frequency change) that a linear per-byte model cannot capture; a small convolutional layer shares weights across time, detects these motifs, and adds only ~2.5k FLOPs/item.  
Failure signal: dev accuracy does not exceed label-linear by ≥0.5% (i.e., ≤90.5% if linear hits 90%).
```

```python
"""label-conv1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input 64 bytes -> normalize -> Conv1D(8 filters, kernel=5, stride=1, no padding) -> ReLU
-> GlobalMaxPool -> Linear(2) -> logits. Trained with Adam, L2, early stopping on last 20% of train.in.
Exported weights: magic 0x434E5631, d, F, K, C; float32 conv_w[F][K], conv_b[F], lin_w[C][F], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 2027
LR, L2, BATCH, PATIENCE = 1e-3, 1e-4, 64, 5
F, K, C = 8, 5, 2          # filters, kernel, classes
VAL_FRAC = 0.2              # last 20% for tuning
MAX_EPOCHS = 200

rng = np.random.default_rng(SEED)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(x):
    # x: uint8 [N, 64] -> float32 [N, 64] in [-1, 1]
    return (x.astype(np.float32) - 128.0) / 128.0

def init_params(d):
    # He init for conv, Xavier for linear
    conv_w = rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w = rng.normal(0, math.sqrt(2.0 / F), (C, F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    return conv_w, conv_b, lin_w, lin_b

def forward(x, conv_w, conv_b, lin_w, lin_b):
    # x: [N, d] float32
    N, d = x.shape
    # Conv1D: [N, d-K+1, F]
    conv_out = np.zeros((N, d - K + 1, F), np.float32)
    for f in range(F):
        for i in range(d - K + 1):
            conv_out[:, i, f] = np.dot(x[:, i:i+K], conv_w[f]) + conv_b[f]
    np.maximum(conv_out, 0, out=conv_out)          # ReLU
    pool = conv_out.max(axis=1)                    # [N, F]
    logits = pool @ lin_w.T + lin_b                # [N, C]
    return logits, pool

def loss_grad(logits, y):
    # softmax cross-entropy gradient wrt logits
    max_log = logits.max(axis=1, keepdims=True)
    exp = np.exp(logits - max_log)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)                          # [N, C]

def backward(grad_logits, pool, x, conv_w, lin_w):
    # grad_logits: [N, C]
    # Linear grads
    grad_lin_w = grad_logits.T @ pool              # [C, F]
    grad_lin_b = grad_logits.sum(axis=0)           # [C]
    grad_pool = grad_logits @ lin_w                # [N, F]

    # Max-pool grad: route to max positions
    N, d = x.shape
    # We need the max indices from forward; recompute conv_out to get them
    conv_out = np.zeros((N, d - K + 1, F), np.float32)
    for f in range(F):
        for i in range(d - K + 1):
            conv_out[:, i, f] = np.dot(x[:, i:i+K], conv_w[f])
    np.maximum(conv_out, 0, out=conv_out)
    max_idx = conv_out.argmax(axis=1)              # [N, F]

    grad_conv = np.zeros_like(conv_out)            # [N, d-K+1, F]
    for n in range(N):
        for f in range(F):
            grad_conv[n, max_idx[n, f], f] = grad_pool[n, f]

    # ReLU grad already applied by zeroing negative positions (grad_conv only at max positions which are >0)
    # Conv weight grads
    grad_conv_w = np.zeros_like(conv_w)
    grad_conv_b = np.zeros_like(conv_b)
    for f in range(F):
        for i in range(K):
            grad_conv_w[f, i] = np.dot(x[:, i:i+d-K+1].T, grad_conv[:, :, f]).sum()
        grad_conv_b[f] = grad_conv[:, :, f].sum()
    # L2
    grad_conv_w += L2 * conv_w
    grad_lin_w += L2 * lin_w
    return grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    # Split: first 80% train, last 20% validation (tuning)
    n = len(X)
    split = int(n * (1 - VAL_FRAC))
    X_tr, y_tr = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    X_tr = normalize(X_tr)
    X_val = normalize(X_val)

    conv_w, conv_b, lin_w, lin_b = init_params(d)
    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_val_acc = -1.0
    best_epoch = 0
    best_params = None
    wait = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        # Shuffle
        idx = rng.permutation(len(X_tr))
        for s in range(0, len(X_tr), BATCH):
            batch_idx = idx[s:s+BATCH]
            xb, yb = X_tr[batch_idx], y_tr[batch_idx]
            logits, pool = forward(xb, conv_w, conv_b, lin_w, lin_b)
            grad_logits = loss_grad(logits, yb)
            g_conv_w, g_conv_b, g_lin_w, g_lin_b = backward(grad_logits, pool, xb, conv_w, lin_w)
            grads = [g_conv_w, g_conv_b, g_lin_w, g_lin_b]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * g * g
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

        # Validation
        val_logits, _ = forward(X_val, conv_w, conv_b, lin_w, lin_b)
        val_acc = accuracy(val_logits, y_val)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
            wait = 0
        else:
            wait += 1
            if wait >= PATIENCE:
                break

    # Retrain on full data for best_epoch epochs
    X_all = normalize(X)
    conv_w, conv_b, lin_w, lin_b = init_params(d)
    params = [conv_w, conv_b, lin_w, lin_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    for epoch in range(1, best_epoch + 1):
        idx = rng.permutation(len(X_all))
        for s in range(0, len(X_all), BATCH):
            batch_idx = idx[s:s+BATCH]
            xb, yb = X_all[batch_idx], y[batch_idx]
            logits, pool = forward(xb, conv_w, conv_b, lin_w, lin_b)
            grad_logits = loss_grad(logits, yb)
            g_conv_w, g_conv_b, g_lin_w, g_lin_b = backward(grad_logits, pool, xb, conv_w, lin_w)
            grads = [g_conv_w, g_conv_b, g_lin_w, g_lin_b]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * g
                v[i] = beta2 * v[i] + (1 - beta2) * g * g
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    # magic, d, F, K, C
    header = struct.pack("<5i", 0x434E5631, d, F, K, C)
    body = (conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0/1). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    size_t expected = 20 + (size_t)(F*K + F + C*F + C) * 4;
    if ((size_t)nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += F*K;
    const float *conv_b = p; p += F;
    const float *lin_w  = p; p += C*F;
    const float *lin_b  = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc((d - K + 1) * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize to [-1,1]
        float xf[64];
        for (int j = 0; j < d; j++) xf[j] = (xi[j] - 128.0f) / 128.0f;

        // Conv1D + ReLU
        int T = d - K + 1;
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < T; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) sum += xf[t+kk] * conv_w[f*K + kk];
                if (sum < 0) sum = 0;
                conv_out[t*F + f] = sum;
                if (sum > maxv) maxv = sum;
            }
            pool[f] = maxv;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * lin_w[c*F + f];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```