```hypothesis
Family: label-tinycnn. A tiny 1D CNN (8 filters, kernel 5, ReLU, global average pooling, linear) captures local temporal anomalies (spikes, level shifts, frequency changes) better than a linear model. If dev accuracy does not beat label-linear by ≥0.5%, the extra complexity is not justified.
```

```python
"""label-tinycnn: 1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
CONFIGS = [
    {"F": 8, "K": 5, "lr": 1e-3, "epochs": 50, "batch": 64, "L2": 1e-4}
]

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def init_params(cfg, d, C):
    F, K = cfg["F"], cfg["K"]
    rng = np.random.default_rng(SEED)
    # Xavier init for conv
    W_conv = rng.normal(0, math.sqrt(2.0 / (K)), size=(F, K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    # Xavier init for fc
    W_fc = rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)
    return {"W_conv": W_conv, "b_conv": b_conv, "W_fc": W_fc, "b_fc": b_fc}

def forward(x, params, cfg):
    """x: (N, d) normalized float32. Returns logits, out_conv, out_relu, feat."""
    N, d = x.shape
    F, K = cfg["F"], cfg["K"]
    C = params["W_fc"].shape[1]
    W_conv, b_conv = params["W_conv"], params["b_conv"]
    W_fc, b_fc = params["W_fc"], params["b_fc"]
    pad = K // 2
    x_pad = np.pad(x, ((0,0),(pad,pad)), mode='constant').astype(np.float32)
    out_conv = np.zeros((N, F, d), np.float32)
    for f in range(F):
        for k in range(K):
            out_conv[:, f, :] += W_conv[f, k] * x_pad[:, k:k+d]
        out_conv[:, f, :] += b_conv[f]
    out_relu = np.maximum(out_conv, 0, dtype=np.float32)
    feat = out_relu.mean(axis=2)          # (N, F)
    logits = feat @ W_fc + b_fc           # (N, C)
    return logits, out_conv, out_relu, feat

def compute_grads(xb, yb, params, cfg):
    N = xb.shape[0]
    F, K = cfg["F"], cfg["K"]
    C = params["W_fc"].shape[1]
    L2 = cfg["L2"]
    logits, out_conv, out_relu, feat = forward(xb, params, cfg)
    # softmax cross-entropy gradient
    max_logits = logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits - max_logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    grad_logits = probs
    grad_logits[np.arange(N), yb] -= 1.0
    grad_logits /= N
    # fc gradients
    grad_W_fc = feat.T @ grad_logits + L2 * params["W_fc"]
    grad_b_fc = grad_logits.sum(axis=0)
    # pooling backward
    grad_feat = grad_logits @ params["W_fc"].T          # (N, F)
    grad_out_relu = grad_feat[:, :, None] / xb.shape[1] # (N, F, d)
    # ReLU backward
    grad_out_conv = grad_out_relu * (out_conv > 0)
    # conv backward
    grad_W_conv = np.zeros_like(params["W_conv"])
    grad_b_conv = np.zeros_like(params["b_conv"])
    pad = K // 2
    x_pad = np.pad(xb, ((0,0),(pad,pad)), mode='constant')
    for f in range(F):
        grad_b_conv[f] = grad_out_conv[:, f, :].sum()
        for k in range(K):
            grad_W_conv[f, k] = (grad_out_conv[:, f, :] * x_pad[:, k:k+xb.shape[1]]).sum()
    grad_W_conv += L2 * params["W_conv"]
    return {"W_conv": grad_W_conv, "b_conv": grad_b_conv,
            "W_fc": grad_W_fc, "b_fc": grad_b_fc}

def update_adam(params, grads, state, t, lr):
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    for key in params:
        m, v = state[key]
        g = grads[key]
        m *= beta1; m += (1 - beta1) * g
        v *= beta2; v += (1 - beta2) * g * g
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        params[key] -= lr * m_hat / (np.sqrt(v_hat) + eps)

def evaluate(X, y, params, cfg):
    logits, _, _, _ = forward(X, params, cfg)
    preds = logits.argmax(axis=1)
    return (preds == y).mean()

def save_weights(path, mean, std, params, cfg, d, C):
    F, K = cfg["F"], cfg["K"]
    magic = 0x414E4F4D  # "ANOM"
    version = 1
    header = struct.pack("<7I", magic, version, d, F, K, C, 0)  # last 0 reserved
    # mean, std, W_conv, b_conv, W_fc, b_fc
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            params["W_conv"].astype("<f4").tobytes() +
            params["b_conv"].astype("<f4").tobytes() +
            params["W_fc"].astype("<f4").tobytes() +
            params["b_fc"].astype("<f4").tobytes())
    open(path, "wb").write(header + body)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]
    val_size = n // 5
    train_size = n - val_size
    train_idx = np.arange(train_size)
    val_idx = np.arange(train_size, n)
    X_train, y_train = X[train_idx], y[train_idx]
    X_val, y_val = X[val_idx], y[val_idx]

    # per-feature normalization on train split
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    def normalize(X): return (X.astype(np.float32) - mean) / std
    X_train_n = normalize(X_train)
    X_val_n = normalize(X_val)

    best_val_acc = -1.0
    best_cfg = None
    best_epoch = 0
    best_params = None

    for cfg in CONFIGS:
        params = init_params(cfg, d, C)
        state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
        t = 0
        for epoch in range(cfg["epochs"]):
            rng = np.random.default_rng(SEED + epoch * 1000)
            perm = rng.permutation(train_size)
            for i in range(0, train_size, cfg["batch"]):
                idx = perm[i:i+cfg["batch"]]
                grads = compute_grads(X_train_n[idx], y_train[idx], params, cfg)
                t += 1
                update_adam(params, grads, state, t, cfg["lr"])
            val_acc = evaluate(X_val_n, y_val, params, cfg)
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                best_cfg = cfg
                best_epoch = epoch + 1
                best_params = {k: v.copy() for k, v in params.items()}
        print(f"cfg {cfg}: best val acc {best_val_acc:.4f} at epoch {best_epoch}", file=sys.stderr)

    # Retrain on all data for best_epoch epochs
    X_all_n = normalize(X)
    params = init_params(best_cfg, d, C)
    state = {k: (np.zeros_like(v), np.zeros_like(v)) for k, v in params.items()}
    t = 0
    for epoch in range(best_epoch):
        rng = np.random.default_rng(SEED + epoch * 1000)
        perm = rng.permutation(n)
        for i in range(0, n, best_cfg["batch"]):
            idx = perm[i:i+best_cfg["batch"]]
            grads = compute_grads(X_all_n[idx], y[idx], params, best_cfg)
            t += 1
            update_adam(params, grads, state, t, best_cfg["lr"])

    save_weights(sys.argv[4], mean, std, params, best_cfg, d, C)

if __name__ == "__main__":
    main()
```

```c
/* label-tinycnn inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0 or 1). */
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
    if (nw < 28) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x414E4F4D || hd[1] != 1) { fprintf(stderr, "bad magic/version\n"); return 3; }
    int d = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || C != 2) { fprintf(stderr, "unexpected d=%d C=%d\n", d, C); return 3; }
    long expected = 28L + 4L * (2*d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(wb + 28);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *W_conv = ptr; ptr += F * K;
    const float *b_conv = ptr; ptr += F;
    const float *W_fc = ptr; ptr += F * C;
    const float *b_fc = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(F * d * sizeof(float));
    float *feat = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        float xnorm[64];
        for (int j = 0; j < d; j++) {
            float s = std[j];
            xnorm[j] = (xi[j] - mean[j]) / (s ? s : 1.0f);
        }

        // Conv1D with zero padding
        int pad = K / 2;
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - pad;
                    if (idx >= 0 && idx < d) sum += W_conv[f * K + kk] * xnorm[idx];
                }
                conv_out[f * d + t] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[f * d + t];
            feat[f] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += feat[f] * W_fc[f * C + c];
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