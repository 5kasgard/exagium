```hypothesis
Family: label-conv1d (tiny 1D CNN). A linear model cannot capture local temporal patterns like a single-sample spike, a sustained level shift, or a frequency change. A 1D convolution with 4 filters of width 3, ReLU, global average pooling, and a linear head adds only ~150 parameters and ~800 FLOPs/item. It should detect these anomalies better than a per-position linear model. If dev accuracy does not exceed label-linear by at least 0.5 %, the hypothesis fails.
```

```python
"""label-conv1d: tiny 1D CNN for anomaly detection on 64-sample quantized sinusoids.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: per-position z-score -> Conv1d(1->4, kernel=3, valid) -> ReLU -> GlobalAvgPool -> Linear(4->2).
Trains on first 80% of train.in, validates on last 20% for early stopping, then retrains on all 4000.
Weights format: magic 0x434E5631, d, C, out_ch, k_sz, mean[d], std[d], W_conv[out_ch][k_sz], b_conv[out_ch], W_lin[out_ch][C], b_lin[C] (all float32)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
BATCH = 64
MAX_EPOCHS = 100
PATIENCE = 10
OUT_CH = 4
KERNEL = 3
L2 = 1e-4

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]

    # split: last 20% for validation (tuning split)
    val_sz = n // 5
    trn_sz = n - val_sz
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)

    # normalization stats on training split only
    X_trn, X_val = X[:trn_sz], X[trn_sz:]
    y_trn, y_val = y[:trn_sz], y[trn_sz:]
    mean = X_trn.mean(axis=0).astype(np.float32)
    std = X_trn.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    def normalize(X_raw):
        return ((X_raw.astype(np.float32) - mean) / std).astype(np.float32)

    Z_trn = normalize(X_trn)
    Z_val = normalize(X_val)

    # model parameters
    # conv: (out_ch, kernel)
    W_conv = (rng.uniform(-1, 1, (OUT_CH, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    b_conv = np.zeros(OUT_CH, np.float32)
    # linear: (out_ch, C)
    W_lin = (rng.uniform(-1, 1, (OUT_CH, C)) * math.sqrt(6.0 / OUT_CH)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Z_batch):
        # Z_batch: (B, d)
        B = Z_batch.shape[0]
        # conv valid: output length d - KERNEL + 1
        L = d - KERNEL + 1
        conv_out = np.zeros((B, OUT_CH, L), np.float32)
        for c in range(OUT_CH):
            for k in range(KERNEL):
                conv_out[:, c, :] += Z_batch[:, k:k+L] * W_conv[c, k]
            conv_out[:, c, :] += b_conv[c]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global average pooling
        pooled = conv_out.mean(axis=2)  # (B, OUT_CH)
        # linear
        logits = pooled @ W_lin + b_lin  # (B, C)
        return logits, pooled, conv_out

    def loss_grad(logits, y_batch):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        grad_logits = probs / B
        return grad_logits.astype(np.float32)

    def backward(grad_logits, pooled, conv_out, Z_batch):
        B = Z_batch.shape[0]
        L = d - KERNEL + 1
        # linear grads
        grad_W_lin = pooled.T @ grad_logits + L2 * W_lin
        grad_b_lin = grad_logits.sum(axis=0)
        # grad pooled
        grad_pooled = grad_logits @ W_lin.T  # (B, OUT_CH)
        # grad conv_out (after pooling)
        grad_conv_out = grad_pooled[:, :, None] / L  # (B, OUT_CH, L)
        # ReLU grad
        grad_conv_out[conv_out <= 0] = 0
        # conv grads
        grad_W_conv = np.zeros_like(W_conv)
        grad_b_conv = np.zeros_like(b_conv)
        grad_Z = np.zeros_like(Z_batch)
        for c in range(OUT_CH):
            grad_b_conv[c] = grad_conv_out[:, c, :].sum()
            for k in range(KERNEL):
                grad_W_conv[c, k] = (grad_conv_out[:, c, :] * Z_batch[:, k:k+L]).sum() + L2 * W_conv[c, k]
                grad_Z[:, k:k+L] += grad_conv_out[:, c, :] * W_conv[c, k]
        return [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin], grad_Z

    t = 0
    best_val_acc = -1
    best_epoch = 0
    best_params = None

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(trn_sz)
        for s in range(0, trn_sz, BATCH):
            idx_batch = order[s:s+BATCH]
            Z_batch = Z_trn[idx_batch]
            y_batch = y_trn[idx_batch]
            logits, pooled, conv_out = forward(Z_batch)
            grad_logits = loss_grad(logits, y_batch)
            grads, _ = backward(grad_logits, pooled, conv_out, Z_batch)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation
        logits_val, _, _ = forward(Z_val)
        pred_val = logits_val.argmax(axis=1)
        val_acc = (pred_val == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        elif epoch - best_epoch >= PATIENCE:
            break

    # retrain on full data for best_epoch+1 epochs
    params = best_params
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    Z_all = normalize(X)
    for epoch in range(best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s+BATCH]
            Z_batch = Z_all[idx_batch]
            y_batch = y[idx_batch]
            logits, pooled, conv_out = forward(Z_batch)
            grad_logits = loss_grad(logits, y_batch)
            grads, _ = backward(grad_logits, pooled, conv_out, Z_batch)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    W_conv, b_conv, W_lin, b_lin = params

    # write weights.bin
    magic = 0x434E5631  # "CNV1"
    header = struct.pack("<5i", magic, d, C, OUT_CH, KERNEL)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_lin.astype("<f4").tobytes() +
        b_lin.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class index 0 or 1). */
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
    if (hd[0] != 0x434E5631) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], out_ch = hd[3], kernel = hd[4];
    if (d != 64 || C != 2 || out_ch != 4 || kernel != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + (long)d * 2 * 4 + (long)out_ch * kernel * 4 + out_ch * 4 + (long)out_ch * C * 4 + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)out_ch * kernel;
    const float *W_lin = b_conv + out_ch;
    const float *b_lin = W_lin + (long)out_ch * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *znorm = malloc(d * sizeof(float));
    float *conv_out = malloc(out_ch * (d - kernel + 1) * sizeof(float));
    float *pooled = malloc(out_ch * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            znorm[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv1d valid
        int L = d - kernel + 1;
        for (int c = 0; c < out_ch; c++) {
            for (int l = 0; l < L; l++) {
                float sum = b_conv[c];
                for (int kk = 0; kk < kernel; kk++) {
                    sum += znorm[l + kk] * W_conv[c * kernel + kk];
                }
                conv_out[c * L + l] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global average pooling
        for (int c = 0; c < out_ch; c++) {
            float sum = 0;
            for (int l = 0; l < L; l++) sum += conv_out[c * L + l];
            pooled[c] = sum / L;
        }

        // linear
        for (int cl = 0; cl < C; cl++) {
            float sum = b_lin[cl];
            for (int c = 0; c < out_ch; c++) sum += pooled[c] * W_lin[c * C + cl];
            logits[cl] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int cl = 1; cl < C; cl++) if (logits[cl] > logits[best]) best = cl;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```