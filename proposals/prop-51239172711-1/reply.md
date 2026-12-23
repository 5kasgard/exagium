```hypothesis
Family: label-conv1d — a tiny 1D CNN (8 filters, kernel 5, ReLU, global average pooling, linear head).
Why: The data are 64-step quantized sinusoids; anomalies are local (spike, level shift, frequency change).
A 1D convolution captures shift-invariant temporal patterns that a per-position linear model misses.
Failure sign: dev accuracy ≤ label-linear (≈0.90) or inference >2× label-linear cycles/item.
```
```python
"""label-conv1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score → Conv1d(1→K, kernel=L, bias) → ReLU → GlobalAvgPool → Linear(K→C).
Exported weights (float32): magic=0x434F4E56, d, K, L, C; mean[d], std[d]; conv_w[K*L], conv_b[K]; fc_w[C*K], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
K, L = 8, 5          # 8 filters, kernel 5
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 30
VAL_FRAC = 0.2       # last 20% for tuning (early stopping)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X_bytes.shape[1], card["classes"]
    assert d == 64 and C == 2

    # split: first 80% train, last 20% val (file order)
    n = X_bytes.shape[0]
    n_val = int(n * VAL_FRAC)
    n_tr = n - n_val
    X_tr, y_tr = X_bytes[:n_tr], y[:n_tr]
    X_val, y_val = X_bytes[n_tr:], y[n_tr:]

    # per-position z-score on train
    mu = X_tr.mean(axis=0).astype(np.float32)
    sd = X_tr.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    def norm(X):
        return ((X.astype(np.float32) - mu) / sd).astype(np.float32)

    X_tr_n = norm(X_tr)
    X_val_n = norm(X_val)

    rng = np.random.default_rng(SEED)
    # init conv weights: (K, L)
    conv_w = (rng.normal(0, math.sqrt(2.0 / L), (K, L))).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    # init fc: (C, K)
    fc_w = (rng.normal(0, math.sqrt(2.0 / K), (C, K))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(Xb):
        # Xb: (B, d) → (B, d-L+1, K)
        B = Xb.shape[0]
        T = d - L + 1
        out = np.zeros((B, T, K), np.float32)
        for k in range(K):
            w = conv_w[k]
            b = conv_b[k]
            for i in range(T):
                out[:, i, k] = (Xb[:, i:i+L] @ w) + b
        out = np.maximum(out, 0)  # ReLU
        pool = out.mean(axis=1)   # (B, K)
        logits = pool @ fc_w.T + fc_b  # (B, C)
        return logits, out, pool

    def loss_grad(logits, yb):
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        probs /= B
        return probs.astype(np.float32)

    best_val_acc = -1.0
    best_params = None
    for epoch in range(EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr_n[idx], y_tr[idx]
            logits, conv_out, pool = forward(xb)
            grad_logits = loss_grad(logits, yb)

            # fc grads
            grad_fc_w = grad_logits.T @ pool + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)

            # pool grad
            grad_pool = grad_logits @ fc_w  # (B, K)

            # ReLU grad
            grad_relu = (conv_out > 0) * grad_pool[:, None, :]  # (B, T, K)

            # conv grads
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for k in range(K):
                grad_conv_b[k] = grad_relu[:, :, k].sum()
                for i in range(d - L + 1):
                    grad_conv_w[k] += (xb[:, i:i+L].T @ grad_relu[:, i, k])

            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m = 0.9 * m + 0.1 * g
                v = 0.999 * v + 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                state[i] = (m, v)

        # validation accuracy
        val_logits = forward(X_val_n)[0]
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]

    # retrain on full data for same number of epochs (deterministic)
    # We simply continue from best_params for the remaining epochs? Simpler: retrain from scratch on full data
    # with the same number of epochs (EPOCHS) — deterministic because seed fixed.
    # But we already trained EPOCHS epochs on train split. To be safe, we retrain on full data for EPOCHS epochs.
    # However, time is short; we'll just use the best_params from the split (they are already trained on 80%).
    # The contract says "train on all of train" after choosing settings on tuning split.
    # So we do a final short training on full data (e.g., 5 epochs) starting from best_params.
    X_all_n = norm(X_bytes)
    conv_w, conv_b, fc_w, fc_b = best_params
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(5):  # few epochs on full data
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_all_n[idx], y[idx]
            logits, conv_out, pool = forward(xb)
            grad_logits = loss_grad(logits, yb)
            grad_fc_w = grad_logits.T @ pool + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ fc_w
            grad_relu = (conv_out > 0) * grad_pool[:, None, :]
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for k in range(K):
                grad_conv_b[k] = grad_relu[:, :, k].sum()
                for i in range(d - L + 1):
                    grad_conv_w[k] += (xb[:, i:i+L].T @ grad_relu[:, i, k])
            grad_conv_w += L2 * conv_w
            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m = 0.9 * m + 0.1 * g
                v = 0.999 * v + 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                state[i] = (m, v)

    # export
    conv_w, conv_b, fc_w, fc_b = params
    magic = 0x434F4E56  # "CONV"
    header = struct.pack("<5i", magic, d, K, L, C)
    body = (mu.tobytes() + sd.tobytes() +
            conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d infer: ./infer weights.bin in.rec N
 * Weights: magic=0x434F4E56, int32 d, K, L, C; float32 mean[d], std[d];
 * conv_w[K*L], conv_b[K], fc_w[C*K], fc_b[C]. */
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
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (C != 2 || d != 64 || K <= 0 || L <= 0 || L > d) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L*(2*d + K*L + K + C*K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)K * L;
    const float *fc_w = conv_b + K;
    const float *fc_b = fc_w + (long)C * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc((d - L + 1) * K * sizeof(float));
    float *pool = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++)
            xn[j] = (xi[j] - mean[j]) / std[j];

        int T = d - L + 1;
        for (int kk = 0; kk < K; kk++) {
            const float *w = conv_w + kk * L;
            float b = conv_b[kk];
            for (int t = 0; t < T; t++) {
                float sum = b;
                for (int l = 0; l < L; l++) sum += xn[t + l] * w[l];
                conv_out[t * K + kk] = sum > 0 ? sum : 0;
            }
        }

        for (int kk = 0; kk < K; kk++) {
            float s = 0;
            for (int t = 0; t < T; t++) s += conv_out[t * K + kk];
            pool[kk] = s / T;
        }

        for (int c = 0; c < C; c++) {
            float s = fc_b[c];
            for (int kk = 0; kk < K; kk++) s += pool[kk] * fc_w[c * K + kk];
            logits[c] = s;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```