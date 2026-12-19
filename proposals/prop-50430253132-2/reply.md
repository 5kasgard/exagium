```hypothesis
The anomaly detection task involves local patterns (spikes, level shifts, frequency changes) in 1D time series. A small 1D CNN with weight sharing can capture these local patterns more efficiently than a linear model on per-position one-hot features, achieving higher accuracy with fewer parameters and lower inference cost. If the CNN does not beat label-linear on dev accuracy, or if its inference cost per item exceeds label-linear's, the hypothesis fails.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
BATCH = 64
MAX_EPOCHS = 20
TUNE_FRAC = 0.2

# Hyperparameter grid for tuning split
GRID = {
    'filters': [8, 16],
    'kernel': [3, 5],
    'lr': [1e-3, 3e-3],
    'l2': [0.0, 1e-4],
}

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, K):
    # x: (N, L) -> (N*L, K) with padding same
    N, L = x.shape
    pad = (K - 1) // 2
    x_pad = np.pad(x, ((0,0),(pad,pad)), mode='constant')
    # sliding_window_view requires numpy >= 1.20
    cols = np.lib.stride_tricks.sliding_window_view(x_pad, K, axis=1)  # (N, L, K)
    return cols.reshape(-1, K)

def col2im(dcol, N, L, K):
    # dcol: (N*L, K) -> dx: (N, L)
    pad = (K - 1) // 2
    dx_pad = np.zeros((N, L + 2*pad), dtype=np.float32)
    dcol = dcol.reshape(N, L, K)
    for k in range(K):
        dx_pad[:, k:k+L] += dcol[:, :, k]
    return dx_pad[:, pad:-pad]

class CNN:
    def __init__(self, L, F, K, C, lr, l2, rng):
        self.L, self.F, self.K, self.C = L, F, K, C
        self.lr, self.l2 = lr, l2
        # He init for ReLU
        self.W1 = (rng.normal(0, math.sqrt(2.0/(K)), (F, K))).astype(np.float32)
        self.b1 = np.zeros(F, np.float32)
        self.W2 = (rng.normal(0, math.sqrt(2.0/F), (C, F))).astype(np.float32)
        self.b2 = np.zeros(C, np.float32)
        # Adam state
        self.m1, self.v1 = np.zeros_like(self.W1), np.zeros_like(self.W1)
        self.mb1, self.vb1 = np.zeros_like(self.b1), np.zeros_like(self.b1)
        self.m2, self.v2 = np.zeros_like(self.W2), np.zeros_like(self.W2)
        self.mb2, self.vb2 = np.zeros_like(self.b2), np.zeros_like(self.b2)
        self.t = 0

    def forward(self, x):
        # x: (N, L)
        N = x.shape[0]
        col = im2col(x, self.K)                 # (N*L, K)
        conv = col @ self.W1.T + self.b1        # (N*L, F)
        conv = conv.reshape(N, self.L, self.F)
        relu = np.maximum(conv, 0)
        pool = relu.mean(axis=1)                # (N, F)
        logits = pool @ self.W2.T + self.b2     # (N, C)
        return logits, pool, relu, col

    def loss_grad(self, logits, y):
        # softmax cross-entropy gradient
        N = logits.shape[0]
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(N), y] -= 1.0
        return probs / N  # (N, C)

    def backward(self, dlogits, pool, relu, col, x):
        N = x.shape[0]
        # Linear layer gradients
        dW2 = dlogits.T @ pool + self.l2 * self.W2
        db2 = dlogits.sum(axis=0)
        dpool = dlogits @ self.W2                 # (N, F)

        # Global average pool gradient
        drelu = dpool[:, None, :] / self.L        # (N, 1, F)
        drelu *= (relu > 0)                       # ReLU mask
        drelu_flat = drelu.reshape(-1, self.F)    # (N*L, F)

        # Conv layer gradients
        dW1 = drelu_flat.T @ col + self.l2 * self.W1
        db1 = drelu_flat.sum(axis=0)
        dcol = drelu_flat @ self.W1               # (N*L, K)
        dx = col2im(dcol, N, self.L, self.K)      # (N, L) - not used further

        return dW1, db1, dW2, db2

    def adam_step(self, grads, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        (dW1, db1, dW2, db2) = grads
        for p, g, m, v in [
            (self.W1, dW1, self.m1, self.v1),
            (self.b1, db1, self.mb1, self.vb1),
            (self.W2, dW2, self.m2, self.v2),
            (self.b2, db2, self.mb2, self.vb2),
        ]:
            m *= beta1; m += (1-beta1) * g
            v *= beta2; v += (1-beta2) * g * g
            m_hat = m / (1 - beta1**self.t)
            v_hat = v / (1 - beta2**self.t)
            p -= self.lr * m_hat / (np.sqrt(v_hat) + eps)

def evaluate(model, X, y):
    logits, _, _, _ = model.forward(X)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def train_model(X_tr, y_tr, X_val, y_val, F, K, lr, l2, rng):
    C = 2
    L = X_tr.shape[1]
    model = CNN(L, F, K, C, lr, l2, rng)
    n = X_tr.shape[0]
    order = np.arange(n)
    for epoch in range(MAX_EPOCHS):
        rng.shuffle(order)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr[idx], y_tr[idx]
            logits, pool, relu, col = model.forward(xb)
            dlogits = model.loss_grad(logits, yb)
            grads = model.backward(dlogits, pool, relu, col, xb)
            model.adam_step(grads)
    return model, evaluate(model, X_val, y_val)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    L = X.shape[1]
    C = card["classes"]
    assert L == 64 and C == 2

    # Split train / tune (last 20% by file order)
    n = X.shape[0]
    split = int(n * (1 - TUNE_FRAC))
    X_tr, X_val = X[:split], X[split:]
    y_tr, y_val = y[:split], y[split:]

    # Per-position normalization on training split
    mu = X_tr.mean(axis=0).astype(np.float32)
    sd = X_tr.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_tr_n = (X_tr - mu) / sd
    X_val_n = (X_val - mu) / sd

    rng = np.random.default_rng(SEED)
    best_acc, best_cfg, best_model = -1, None, None
    for F in GRID['filters']:
        for K in GRID['kernel']:
            for lr in GRID['lr']:
                for l2 in GRID['l2']:
                    model, acc = train_model(X_tr_n, y_tr, X_val_n, y_val, F, K, lr, l2, rng)
                    if acc > best_acc:
                        best_acc, best_cfg, best_model = acc, (F, K, lr, l2), model
                    print(f"  F={F} K={K} lr={lr} l2={l2} -> val_acc={acc:.4f}")

    print(f"Best config: F={best_cfg[0]} K={best_cfg[1]} lr={best_cfg[2]} l2={best_cfg[3]} acc={best_acc:.4f}")

    # Retrain on full data
    X_full_n = (X - mu) / sd
    final_model, _ = train_model(X_full_n, y, X_full_n, y, *best_cfg, rng)  # reuse same epochs
    # Save weights
    F, K = best_cfg[0], best_cfg[1]
    magic = 0x314E4E43  # 'CNN1'
    hdr = struct.pack("<5i", magic, L, F, K, C)
    out = hdr
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += final_model.W1.astype("<f4").tobytes()
    out += final_model.b1.astype("<f4").tobytes()
    out += final_model.W2.astype("<f4").tobytes()
    out += final_model.b2.astype("<f4").tobytes()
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
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x314E4E43) { fprintf(stderr, "bad magic\n"); return 3; }
    int L = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (L != 64 || C != 2 || F <= 0 || K <= 0 || K > L) { fprintf(stderr, "bad dims\n"); return 3; }
    int pad = (K - 1) / 2;
    size_t expected = 20 + (size_t)L*2*4 + (size_t)F*K*4 + (size_t)F*4 + (size_t)C*F*4 + (size_t)C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + L;
    const float *W1 = sd + L;
    const float *b1 = W1 + (size_t)F * K;
    const float *W2 = b1 + F;
    const float *b2 = W2 + (size_t)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc((size_t)L * F * sizeof(float));
    float *pool = malloc((size_t)F * sizeof(float));
    float *logits = malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }

        // Normalize
        float xnorm[64];
        for (int j = 0; j < L; j++) xnorm[j] = (xi[j] - mu[j]) / sd[j];

        // Conv1D with padding same, ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = W1 + f * K;
            float b = b1[f];
            for (int j = 0; j < L; j++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    if (idx >= 0 && idx < L) sum += xnorm[idx] * wf[kk];
                }
                conv_out[j * F + f] = sum > 0 ? sum : 0;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int j = 0; j < L; j++) sum += conv_out[j * F + f];
            pool[f] = sum / L;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            const float *wc = W2 + c * F;
            for (int f = 0; f < F; f++) sum += pool[f] * wc[f];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```