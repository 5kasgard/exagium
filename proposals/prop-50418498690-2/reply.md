```hypothesis
Family: label-conv1d — a tiny 1D CNN (16 filters, kernel 3, global average pooling, linear head).
Why: Anomalies are local temporal patterns (spike, level shift, frequency change). A shallow convolution captures
shift-invariant features better than per-position linear weights, while staying extremely small (~1k weights) and fast
(~64*16*3 multiply-adds per item). Deterministic numpy training with early stopping on the tuning split (last 20% of
train.in) then retrain on all data. Failure mode: if dev accuracy ≤ label-linear baseline, the family is not justified.
```
```python
"""label-conv1d: tiny 1D CNN for fixed-size ordinal byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1D(16 filters, kernel=3, pad=same) -> ReLU -> GlobalAvgPool -> Linear(2).
Training: Adam lr=1e-3, L2=1e-4, batch=64, early stopping on last 20% of train.in (tuning split), then retrain on all.
Export: magic=0x434F4E56, d, C, F, K; float32 mean[d], std[d]; conv_w[F][K], conv_b[F]; fc_w[F][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH = 1e-3, 1e-4, 64
MAX_EPOCHS, PATIENCE = 100, 10
FILTERS, KERNEL = 16, 3  # kernel=3, pad=same


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def zscore_fit(X):
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)


def zscore_apply(X, mu, sd):
    return ((X.astype(np.float32) - mu) / sd).astype(np.float32)  # (n, d)


def conv1d_forward(x, W, b):  # x: (n, d, 1), W: (F, K), b: (F,) -> (n, d, F)
    n, d, _ = x.shape
    F, K = W.shape
    pad = K // 2
    xp = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode="edge")
    out = np.zeros((n, d, F), np.float32)
    for f in range(F):
        for k in range(K):
            out[:, :, f] += xp[:, k:k + d, 0] * W[f, k]
        out[:, :, f] += b[f]
    return np.maximum(out, 0.0)  # ReLU


def global_avg_pool(h):  # h: (n, d, F) -> (n, F)
    return h.mean(axis=1)


def linear_forward(z, W, b):  # z: (n, F), W: (F, C), b: (C,) -> (n, C)
    return z @ W + b


def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    n = logits.shape[0]
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(n), y] -= 1.0
    grad /= n
    return loss, grad.astype(np.float32)


def adam_step(params, grads, state, t, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    for i, (p, g) in enumerate(zip(params, grads)):
        m, v = state[i]
        m[:] = beta1 * m + (1 - beta1) * g
        v[:] = beta2 * v + (1 - beta2) * g * g
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p -= lr * m_hat / (np.sqrt(v_hat) + eps)


def train_loop(X, y, val_split, rng):
    n, d = X.shape
    val_n = int(n * val_split)
    train_n = n - val_n
    X_tr, y_tr = X[:train_n], y[:train_n]
    X_va, y_va = X[train_n:], y[train_n:]

    # init
    W_conv = (rng.uniform(-1, 1, (FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    b_conv = np.zeros(FILTERS, np.float32)
    W_fc = (rng.uniform(-1, 1, (FILTERS, 2)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    b_fc = np.zeros(2, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    best_loss, best_epoch, best_params = float("inf"), 0, None
    t = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(train_n)
        for s in range(0, train_n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_tr[idx][:, :, None]  # (b, d, 1)
            yb = y_tr[idx]

            h = conv1d_forward(xb, W_conv, b_conv)
            z = global_avg_pool(h)
            logits = linear_forward(z, W_fc, b_fc)
            loss, g_logits = softmax_cross_entropy(logits, yb)

            # backward
            g_z = g_logits @ W_fc.T
            g_W_fc = z.T @ g_logits + L2 * W_fc
            g_b_fc = g_logits.sum(0)
            g_h = g_z[:, None, :] / h.shape[1]  # (b, 1, F) broadcast over d
            g_h[h == 0] = 0.0  # ReLU grad
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            pad = KERNEL // 2
            xb_pad = np.pad(xb, ((0, 0), (pad, pad), (0, 0)), mode="edge")
            for f in range(FILTERS):
                for k in range(KERNEL):
                    g_W_conv[f, k] = (xb_pad[:, k:k + xb.shape[1], 0] * g_h[:, :, f]).sum() + L2 * W_conv[f, k]
                g_b_conv[f] = g_h[:, :, f].sum()
            grads = [g_W_conv, g_b_conv, g_W_fc, g_b_fc]
            t += 1
            adam_step(params, grads, state, t, LR)

        # validation
        xb = X_va[:, :, None]
        h = conv1d_forward(xb, W_conv, b_conv)
        z = global_avg_pool(h)
        logits = linear_forward(z, W_fc, b_fc)
        val_loss, _ = softmax_cross_entropy(logits, y_va)
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_params = [p.copy() for p in params]
        elif epoch - best_epoch >= PATIENCE:
            break
    return best_params, best_epoch + 1  # epochs are 0-indexed


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # per-position z-score on full train
    mu, sd = zscore_fit(X)
    Xn = zscore_apply(X, mu, sd)

    # tune on last 20% (file order)
    best_params, best_epochs = train_loop(Xn, y, 0.2, rng)

    # retrain on all data for best_epochs
    W_conv, b_conv, W_fc, b_fc = best_params
    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = Xn.shape[0]
    for epoch in range(best_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = Xn[idx][:, :, None]
            yb = y[idx]
            h = conv1d_forward(xb, W_conv, b_conv)
            z = global_avg_pool(h)
            logits = linear_forward(z, W_fc, b_fc)
            _, g_logits = softmax_cross_entropy(logits, yb)
            g_z = g_logits @ W_fc.T
            g_W_fc = z.T @ g_logits + L2 * W_fc
            g_b_fc = g_logits.sum(0)
            g_h = g_z[:, None, :] / h.shape[1]
            g_h[h == 0] = 0.0
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            pad = KERNEL // 2
            xb_pad = np.pad(xb, ((0, 0), (pad, pad), (0, 0)), mode="edge")
            for f in range(FILTERS):
                for k in range(KERNEL):
                    g_W_conv[f, k] = (xb_pad[:, k:k + xb.shape[1], 0] * g_h[:, :, f]).sum() + L2 * W_conv[f, k]
                g_b_conv[f] = g_h[:, :, f].sum()
            grads = [g_W_conv, g_b_conv, g_W_fc, g_b_fc]
            t += 1
            adam_step(params, grads, state, t, LR)
    W_conv, b_conv, W_fc, b_fc = params

    # export
    magic = 0x434F4E56  # "CONV"
    out = struct.pack("<5i", magic, d, C, FILTERS, KERNEL)
    out += mu.tobytes() + sd.tobytes()
    out += W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes() + b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d=64). Output: 1 byte class (0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x434F4E56, d, C, F, K
 *   float32 mean[d], std[d]
 *   float32 conv_w[F][K], conv_b[F]
 *   float32 fc_w[F][C], fc_b[C]
 * No dynamic allocation per record; single-threaded, bounds-checked. */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (C != 2 || K != 3 || F != 16 || d != 64) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // conv1d: pad=same (edge), kernel=3, F filters
        int pad = K / 2;
        for (int f = 0; f < F; f++) {
            float b = conv_b[f];
            const float *w = conv_w + f * K;
            for (int t = 0; t < d; t++) {
                float acc = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - pad;
                    if (idx < 0) idx = 0;
                    else if (idx >= d) idx = d - 1;
                    acc += xn[idx] * w[kk];
                }
                conv_out[t * F + f] = acc > 0.0f ? acc : 0.0f; // ReLU
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[t * F + f];
            pool[f] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < F; f++) acc += pool[f] * fc_w[f * C + c];
            logits[c] = acc;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```