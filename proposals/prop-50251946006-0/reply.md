```hypothesis
Family: label-cnn1d. A tiny 1D CNN (one conv layer, ReLU, global max pooling, linear) captures local temporal patterns (spikes, level shifts, frequency changes) that a linear model misses. The 64-sample windows are short, so a few filters of size 3–5 with global max pooling yield a very small, fast model. If dev accuracy does not exceed label-linear by at least 1%, the CNN's inductive bias is insufficient for this anomaly type.
```

```python
import json, math, struct, sys
import numpy as np

# Fixed hyperparameter grid for tuning split (last 20% of train.in)
GRID = {
    'F': [8, 16],
    'K': [3, 5],
    'lr': [1e-3, 3e-3],
    'L2': [1e-4, 1e-3],
}
BATCH = 64
EPOCHS = 50
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def normalize(X):
    # X: (n, 64) uint8 -> float32 in [0,1]
    return (X.astype(np.float32) / 255.0)

def softmax_cross_entropy(logits, y):
    # logits: (n, C), y: (n,)
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(n), y] -= 1.0
    grad /= n
    return loss, grad.astype(np.float32)

def forward(X, W_conv, b_conv, W_fc, b_fc):
    # X: (n, 64)
    n = X.shape[0]
    F, K = W_conv.shape
    C = W_fc.shape[0]
    # conv valid
    conv_out = np.zeros((n, F, 64 - K + 1), dtype=np.float32)
    for f in range(F):
        for k in range(K):
            conv_out[:, f, :] += X[:, k:k+64-K+1] * W_conv[f, k]
        conv_out[:, f, :] += b_conv[f]
    act = np.maximum(conv_out, 0)
    pool = act.max(axis=2)  # (n, F)
    logits = pool @ W_fc.T + b_fc  # (n, C)
    return logits, act, pool

def backward(X, y, logits, act, pool, W_conv, b_conv, W_fc, b_fc, L2):
    n = X.shape[0]
    F, K = W_conv.shape
    C = W_fc.shape[0]
    # grad logits
    _, grad_logits = softmax_cross_entropy(logits, y)
    # grad fc
    grad_W_fc = grad_logits.T @ pool + L2 * W_fc
    grad_b_fc = grad_logits.sum(axis=0)
    grad_pool = grad_logits @ W_fc  # (n, F)
    # grad pool -> grad act (max pooling)
    grad_act = np.zeros_like(act)
    for f in range(F):
        max_pos = act[:, f, :].argmax(axis=1)
        for i in range(n):
            grad_act[i, f, max_pos[i]] = grad_pool[i, f]
    # grad act -> grad conv (ReLU)
    grad_conv = grad_act * (act > 0)
    # grad conv -> grad W_conv, b_conv
    grad_W_conv = np.zeros_like(W_conv)
    grad_b_conv = np.zeros_like(b_conv)
    for f in range(F):
        for k in range(K):
            grad_W_conv[f, k] = np.sum(grad_conv[:, f, :] * X[:, k:k+64-K+1]) + L2 * W_conv[f, k]
        grad_b_conv[f] = grad_conv[:, f, :].sum()
    # grad input (not needed)
    return grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc

def train_model(X_tr, y_tr, X_val, y_val, F, K, lr, L2, epochs, seed):
    rng = np.random.default_rng(seed)
    C = 2
    # init
    W_conv = rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32)
    b_conv = np.zeros(F, dtype=np.float32)
    W_fc = rng.normal(0, math.sqrt(2.0 / F), (C, F)).astype(np.float32)
    b_fc = np.zeros(C, dtype=np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    n = X_tr.shape[0]
    best_val_acc = 0.0
    best_params = None
    for ep in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_tr[idx], y_tr[idx]
            logits, act, pool = forward(Xb, W_conv, b_conv, W_fc, b_fc)
            grads = backward(Xb, yb, logits, act, pool, W_conv, b_conv, W_fc, b_fc, L2)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= lr * m_hat / (np.sqrt(v_hat) + 1e-8)
        # validation
        logits_val, _, _ = forward(X_val, W_conv, b_conv, W_fc, b_fc)
        pred = logits_val.argmax(axis=1)
        val_acc = (pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
    return best_params, best_val_acc

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    # split: last 20% for tuning
    n = X_all.shape[0]
    split = int(0.8 * n)
    X_tr_full, y_tr_full = X_all[:split], y_all[:split]
    X_val, y_val = X_all[split:], y_all[split:]
    X_tr_full = normalize(X_tr_full)
    X_val = normalize(X_val)
    # grid search
    best_score = -1
    best_hp = None
    best_params = None
    for F in GRID['F']:
        for K in GRID['K']:
            for lr in GRID['lr']:
                for L2 in GRID['L2']:
                    params, score = train_model(X_tr_full, y_tr_full, X_val, y_val, F, K, lr, L2, EPOCHS, SEED)
                    if score > best_score:
                        best_score = score
                        best_hp = (F, K, lr, L2)
                        best_params = params
    print(f"Best hyperparams: F={best_hp[0]}, K={best_hp[1]}, lr={best_hp[2]}, L2={best_hp[3]}, val_acc={best_score:.4f}")
    # retrain on all train data
    X_all_norm = normalize(X_all)
    final_params, _ = train_model(X_all_norm, y_all, X_val, y_val, *best_hp, EPOCHS, SEED)
    W_conv, b_conv, W_fc, b_fc = final_params
    F, K = W_conv.shape
    # write weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, F, K, C)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (C != 2 || d != 64 || F <= 0 || K <= 0 || K > d) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (F * K + F + C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + F * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * F * (d - K + 1));
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize input to [0,1]
        float in[64];
        for (int j = 0; j < d; j++) in[j] = xi[j] / 255.0f;
        // conv + ReLU
        int out_len = d - K + 1;
        for (int f = 0; f < F; f++) {
            const float *w = W_conv + f * K;
            float bias = b_conv[f];
            for (int p = 0; p < out_len; p++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) sum += in[p + kk] * w[kk];
                conv_out[f * out_len + p] = sum > 0 ? sum : 0;
            }
        }
        // global max pooling
        for (int f = 0; f < F; f++) {
            float mx = -1e30;
            for (int p = 0; p < out_len; p++) {
                float v = conv_out[f * out_len + p];
                if (v > mx) mx = v;
            }
            pool[f] = mx;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pool[f] * W_fc[c * F + f];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```