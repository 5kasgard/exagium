```hypothesis
A tiny 1D CNN (8 filters × kernel 3, global average pooling, linear head) captures local temporal patterns
(spikes, level shifts, frequency changes) that per-byte linear models miss. With only ~500 parameters it stays
extremely fast. If dev accuracy does not exceed label-linear by ≥0.5 pp, the family does not justify its complexity.
```
```python
"""CNN1D family for fixed-byte label tasks: 1D conv (kernel 3, 8 filters) + ReLU + global avg pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, BETA1, BETA2, EPS = 1e-3, 0.9, 0.999, 1e-8
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 200
VAL_FRACTION = 0.2  # last 20% for tuning split
N_FILTERS, KERNEL = 8, 3
PAD = KERNEL // 2  # =1, keeps length 64


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def he_init(fan_in, fan_out, rng):
    return (rng.uniform(-1, 1, (fan_in, fan_out)) * math.sqrt(6.0 / fan_in)).astype(np.float32)


def forward(x, W1, b1, W2, b2):
    """x: (B, 64) -> logits: (B, 2)"""
    B = x.shape[0]
    # conv1d: (B, 64) -> (B, 8, 64)
    conv = np.zeros((B, N_FILTERS, 64), np.float32)
    for f in range(N_FILTERS):
        for t in range(64):
            s = b1[f]
            for k in range(KERNEL):
                idx = t - PAD + k
                if 0 <= idx < 64:
                    s += x[:, idx] * W1[f, k]
            conv[:, f, t] = s
    # ReLU
    np.maximum(conv, 0, out=conv)
    # global average pooling -> (B, 8)
    pooled = conv.mean(axis=2)
    # linear -> (B, 2)
    logits = pooled @ W2 + b2
    return logits, conv, pooled


def softmax_cross_entropy(logits, y):
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    grad = probs.copy()
    grad[np.arange(len(y)), y] -= 1.0
    grad /= len(y)
    return loss, grad.astype(np.float32), probs


def backward(grad_logits, conv, pooled, x, W2):
    """grad_logits: (B,2) -> grads for W1,b1,W2,b2"""
    B = x.shape[0]
    # linear grads
    grad_W2 = pooled.T @ grad_logits  # (8,2)
    grad_b2 = grad_logits.sum(axis=0)  # (2,)
    grad_pooled = grad_logits @ W2.T   # (B,8)
    # pool grad (broadcast over time)
    grad_conv = grad_pooled[:, :, None] / 64.0  # (B,8,64)
    # ReLU grad
    grad_conv[conv == 0] = 0.0
    # conv grads
    grad_W1 = np.zeros((N_FILTERS, KERNEL), np.float32)
    grad_b1 = np.zeros(N_FILTERS, np.float32)
    grad_x = np.zeros_like(x)
    for f in range(N_FILTERS):
        grad_b1[f] = grad_conv[:, f, :].sum()
        for k in range(KERNEL):
            idx = np.arange(64) - PAD + k
            mask = (idx >= 0) & (idx < 64)
            if mask.any():
                valid_idx = idx[mask]
                grad_W1[f, k] = (grad_conv[:, f, mask] * x[:, valid_idx]).sum()
                grad_x[:, valid_idx] += grad_conv[:, f, mask] * W1[f, k]
    return grad_W1, grad_b1, grad_W2, grad_b2, grad_x


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64 and card["classes"] == 2

    rng = np.random.default_rng(SEED)

    # split: last 20% for validation (tuning split)
    val_n = int(n * VAL_FRACTION)
    train_n = n - val_n
    idx = np.arange(n)
    X_train, X_val = X_bytes[:train_n], X_bytes[train_n:]
    y_train, y_val = y[:train_n], y[train_n:]

    # compute mean/std on training part only
    mu = X_train.mean(axis=0).astype(np.float32)
    sd = X_train.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    def normalize(X):
        return ((X.astype(np.float32) - mu) / sd).astype(np.float32)

    X_train_n = normalize(X_train)
    X_val_n = normalize(X_val)

    # initialize weights
    W1 = he_init(KERNEL, N_FILTERS, rng)          # (8,3)
    b1 = np.zeros(N_FILTERS, np.float32)
    W2 = he_init(N_FILTERS, 2, rng)               # (8,2)
    b2 = np.zeros(2, np.float32)

    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    best_val_acc = -1.0
    best_params = None
    best_epoch = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        # shuffle
        perm = rng.permutation(train_n)
        for s in range(0, train_n, BATCH):
            batch_idx = perm[s:s + BATCH]
            xb = X_train_n[batch_idx]
            yb = y_train[batch_idx]

            logits, conv, pooled = forward(xb, W1, b1, W2, b2)
            loss, grad_logits, _ = softmax_cross_entropy(logits, yb)

            grad_W1, grad_b1, grad_W2, grad_b2, _ = backward(grad_logits, conv, pooled, xb, W2)

            # L2 regularization
            grad_W1 += L2 * W1
            grad_W2 += L2 * W2

            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

        # validation accuracy
        val_logits, _, _ = forward(X_val_n, W1, b1, W2, b2)
        val_pred = val_logits.argmax(axis=1)
        val_acc = (val_pred == y_val).mean()
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            best_epoch = epoch

    # retrain on full data for best_epoch epochs
    mu_full = X_bytes.mean(axis=0).astype(np.float32)
    sd_full = X_bytes.std(axis=0).astype(np.float32)
    sd_full[sd_full == 0] = 1.0
    X_full_n = ((X_bytes.astype(np.float32) - mu_full) / sd_full).astype(np.float32)

    W1, b1, W2, b2 = best_params
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(1, best_epoch + 1):
        perm = rng.permutation(n)
        for s in range(0, n, BATCH):
            batch_idx = perm[s:s + BATCH]
            xb = X_full_n[batch_idx]
            yb = y[batch_idx]

            logits, conv, pooled = forward(xb, W1, b1, W2, b2)
            loss, grad_logits, _ = softmax_cross_entropy(logits, yb)

            grad_W1, grad_b1, grad_W2, grad_b2, _ = backward(grad_logits, conv, pooled, xb, W2)

            grad_W1 += L2 * W1
            grad_W2 += L2 * W2

            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # export weights
    # magic "CNN1" = 0x314E4E43 little-endian
    magic = 0x314E4E43
    hdr = struct.pack("<5i", magic, d, N_FILTERS, KERNEL, 2)
    out = hdr
    out += mu_full.astype("<f4").tobytes()
    out += sd_full.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* CNN1D inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class index. */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x314E4E43) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], nf = hd[2], ks = hd[3], nc = hd[4];
    if (d != 64 || nf != 8 || ks != 3 || nc != 2) { fprintf(stderr, "bad architecture\n"); return 3; }
    int pad = ks / 2;  // 1
    long expected = 20L + 4L * (d * 2 + nf * ks + nf + nf * nc + nc);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *W1 = sd + d;
    const float *b1 = W1 + (long)nf * ks;
    const float *W2 = b1 + nf;
    const float *b2 = W2 + (long)nf * nc;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64];
    float conv[8][64];
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];

        // conv1d + ReLU
        for (int f = 0; f < nf; f++) {
            for (int t = 0; t < d; t++) {
                float s = b1[f];
                for (int kk = 0; kk < ks; kk++) {
                    int idx = t - pad + kk;
                    if (idx >= 0 && idx < d) s += xn[idx] * W1[f * ks + kk];
                }
                conv[f][t] = s > 0.0f ? s : 0.0f;
            }
        }

        // global average pooling
        for (int f = 0; f < nf; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv[f][t];
            pooled[f] = sum / d;
        }

        // linear
        logits[0] = b2[0];
        logits[1] = b2[1];
        for (int f = 0; f < nf; f++) {
            logits[0] += pooled[f] * W2[f * nc + 0];
            logits[1] += pooled[f] * W2[f * nc + 1];
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```