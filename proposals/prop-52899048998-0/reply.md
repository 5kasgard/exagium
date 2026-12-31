```hypothesis
Family: label-tcn1 (tiny 1D temporal convolutional network).  
Why: The anomaly windows are 64-step quantized sinusoids; local convolutions (kernel=3) can detect spikes, level shifts, and frequency changes better than a linear model. With only 4 filters, global average pooling, and a linear head, the model adds ~1k FLOPs/item but captures non‑linear temporal patterns.  
Failure signal: If dev accuracy does not exceed label-linear by ≥0.5 pp, the extra complexity is not justified.
```

```python
"""label-tcn1: tiny 1D CNN for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> conv1d(4 filters, kernel=3, pad=1) -> ReLU
-> global average pooling -> linear(2). Trained with Adam on train split (80%),
hyperparameters chosen on last 20% (tuning split), then retrained on all train.
Weights format (little-endian):
  magic(0x54434E31) d C_out kernel_size C
  mean[d] std[d] (float32)
  conv_W[C_out*3] conv_b[C_out] linear_W[C_out*2] linear_b[2] (float32)
"""
import json, math, struct, sys
import numpy as np

SEED = 1
TUNE_FRAC = 0.2
GRID = {"C_out": [4, 8], "lr": [1e-3, 3e-3], "L2": [1e-4]}
EPOCHS_TUNE = 30
EPOCHS_FULL = 100
BATCH = 64
SAMPLES = 600000

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

class TCN1:
    def __init__(self, d, C_out, rng):
        self.d, self.C_out = d, C_out
        self.kernel = 3
        self.C = 2
        # He init for conv, Xavier for linear
        self.conv_W = (rng.normal(0, math.sqrt(2.0 / (self.kernel)), (C_out, self.kernel)).astype(np.float32))
        self.conv_b = np.zeros(C_out, np.float32)
        self.linear_W = (rng.normal(0, math.sqrt(2.0 / C_out), (C_out, self.C)).astype(np.float32))
        self.linear_b = np.zeros(self.C, np.float32)
        # Adam state
        self.m = [np.zeros_like(p) for p in [self.conv_W, self.conv_b, self.linear_W, self.linear_b]]
        self.v = [np.zeros_like(p) for p in [self.conv_W, self.conv_b, self.linear_W, self.linear_b]]
        self.t = 0

    def forward(self, X):  # X: (N, d) normalized float32
        N = X.shape[0]
        # pad with zeros (since normalized)
        Xp = np.pad(X, ((0,0),(1,1)), mode='constant')  # (N, d+2)
        # conv: (N, d, C_out)
        conv = (Xp[:, :self.d, None] * self.conv_W[:, 0] +
                Xp[:, 1:self.d+1, None] * self.conv_W[:, 1] +
                Xp[:, 2:self.d+2, None] * self.conv_W[:, 2] + self.conv_b)
        h = np.maximum(conv, 0)  # ReLU
        pooled = h.mean(axis=1)  # (N, C_out)
        logits = pooled @ self.linear_W + self.linear_b  # (N, 2)
        return logits, pooled, h, conv

    def backward(self, X, y, logits, pooled, h, conv, L2):
        N = X.shape[0]
        # softmax cross-entropy gradient
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(N), y] -= 1.0
        grad_logits = probs / N  # (N, 2)

        # linear grads
        grad_linear_W = pooled.T @ grad_logits + L2 * self.linear_W
        grad_linear_b = grad_logits.sum(axis=0)

        # pooled grad
        grad_pooled = grad_logits @ self.linear_W.T  # (N, C_out)

        # ReLU grad
        grad_h = grad_pooled[:, None, :] / self.d  # (N, 1, C_out)
        grad_h = grad_h * (conv > 0)  # (N, d, C_out)

        # conv grads
        Xp = np.pad(X, ((0,0),(1,1)), mode='constant')
        grad_conv_W = np.zeros_like(self.conv_W)
        for k in range(self.kernel):
            grad_conv_W[:, k] = (Xp[:, k:k+self.d].T @ grad_h[:, :, k].sum(axis=1)?).sum(axis=0)  # fix: need correct reduction
        # Let's compute properly:
        # conv[:,:,f] = sum_k Xp[:, k:k+d] * W[f,k] + b[f]
        # dL/dW[f,k] = sum_n sum_i Xp[n, i+k] * dL/dconv[n,i,f]
        grad_conv_W = np.zeros((self.C_out, self.kernel), np.float32)
        for f in range(self.C_out):
            for k in range(self.kernel):
                grad_conv_W[f, k] = np.sum(Xp[:, k:k+self.d] * grad_h[:, :, f])
        grad_conv_W += L2 * self.conv_W
        grad_conv_b = grad_h.sum(axis=(0,1)) + L2 * self.conv_b

        return [grad_conv_W, grad_conv_b, grad_linear_W, grad_linear_b]

    def adam_step(self, grads, lr, beta1=0.9, beta2=0.999, eps=1e-8):
        self.t += 1
        params = [self.conv_W, self.conv_b, self.linear_W, self.linear_b]
        for i, (p, g) in enumerate(zip(params, grads)):
            self.m[i] = beta1 * self.m[i] + (1 - beta1) * g
            self.v[i] = beta2 * self.v[i] + (1 - beta2) * (g * g)
            m_hat = self.m[i] / (1 - beta1 ** self.t)
            v_hat = self.v[i] / (1 - beta2 ** self.t)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    N = X.shape[0]
    n_tune = int(N * TUNE_FRAC)
    n_train = N - n_tune

    # split
    X_train, X_tune = X[:n_train], X[n_train:]
    y_train, y_tune = y[:n_train], y[n_train:]

    # per-position normalization on train split
    mu = X_train.mean(axis=0).astype(np.float32)
    sd = X_train.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    def normalize(X):
        return ((X.astype(np.float32) - mu) / sd)

    X_train_n = normalize(X_train)
    X_tune_n = normalize(X_tune)

    best_acc = -1
    best_cfg = None
    best_params = None

    for C_out in GRID["C_out"]:
        for lr in GRID["lr"]:
            for L2 in GRID["L2"]:
                rng = np.random.default_rng(SEED + C_out * 100 + int(lr*1e4) + int(L2*1e4))
                model = TCN1(d, C_out, rng)
                # train on train split
                for epoch in range(EPOCHS_TUNE):
                    order = rng.permutation(n_train)
                    for s in range(0, n_train, BATCH):
                        idx = order[s:s+BATCH]
                        Xb, yb = X_train_n[idx], y_train[idx]
                        logits, pooled, h, conv = model.forward(Xb)
                        grads = model.backward(Xb, yb, logits, pooled, h, conv, L2)
                        model.adam_step(grads, lr)
                # evaluate on tune split
                logits_tune, _, _, _ = model.forward(X_tune_n)
                acc = accuracy(logits_tune, y_tune)
                if acc > best_acc:
                    best_acc = acc
                    best_cfg = (C_out, lr, L2)
                    best_params = [model.conv_W.copy(), model.conv_b.copy(),
                                   model.linear_W.copy(), model.linear_b.copy()]
                print(f"  C_out={C_out} lr={lr} L2={L2} tune_acc={acc:.4f}")

    print(f"Best config: C_out={best_cfg[0]} lr={best_cfg[1]} L2={best_cfg[2]} acc={best_acc:.4f}")

    # retrain on full data with best config
    X_full_n = normalize(X)
    C_out, lr, L2 = best_cfg
    rng = np.random.default_rng(SEED + 999)
    model = TCN1(d, C_out, rng)
    # load best params as initialization? Better to retrain from scratch for determinism.
    # But we can initialize with best_params to speed up? The contract says train on all of train after choosing settings.
    # We'll retrain from scratch with same seed to be deterministic.
    model = TCN1(d, C_out, rng)
    n_full = N
    for epoch in range(EPOCHS_FULL):
        order = rng.permutation(n_full)
        for s in range(0, n_full, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X_full_n[idx], y[idx]
            logits, pooled, h, conv = model.forward(Xb)
            grads = model.backward(Xb, yb, logits, pooled, h, conv, L2)
            model.adam_step(grads, lr)

    # save weights
    magic = 0x54434E31  # TCN1
    header = struct.pack("<5i", magic, d, C_out, 3, C)
    body = (mu.tobytes() + sd.tobytes() +
            model.conv_W.astype("<f4").tobytes() +
            model.conv_b.astype("<f4").tobytes() +
            model.linear_W.astype("<f4").tobytes() +
            model.linear_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-tcn1 inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1). */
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
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x54434E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C_out = hd[2], kernel = hd[3], C = hd[4];
    if (d != 64 || kernel != 3 || C != 2 || C_out < 1 || C_out > 32) {
        fprintf(stderr, "bad header values\n"); return 3; }
    size_t expected = 20 + (size_t)d * 4 * 2 + (size_t)C_out * 3 * 4 + (size_t)C_out * 4 + (size_t)C_out * 2 * 4 + 2 * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_W = (const float *)(std + d);
    const float *conv_b = conv_W + C_out * 3;
    const float *linear_W = conv_b + C_out;
    const float *linear_b = linear_W + C_out * 2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float norm[64];
    float pooled[32];  // max C_out=32
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];
        // convolution + ReLU + global average pooling
        for (int f = 0; f < C_out; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) {
                float val = conv_b[f];
                if (j > 0) val += norm[j-1] * conv_W[f*3 + 0];
                val += norm[j] * conv_W[f*3 + 1];
                if (j + 1 < d) val += norm[j+1] * conv_W[f*3 + 2];
                if (val < 0.0f) val = 0.0f;
                sum += val;
            }
            pooled[f] = sum / d;
        }
        // linear
        scores[0] = linear_b[0];
        scores[1] = linear_b[1];
        for (int f = 0; f < C_out; f++) {
            scores[0] += pooled[f] * linear_W[f*2 + 0];
            scores[1] += pooled[f] * linear_W[f*2 + 1];
        }
        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```