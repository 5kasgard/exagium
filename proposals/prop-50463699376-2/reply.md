```hypothesis
Family: label-cnn1d – a tiny 1D CNN (8 filters, kernel 5, global max-pool, linear head).  
Why: anomalies are local (spike, level shift) or spectral (frequency change); a small convolutional front-end captures these patterns better than a position-wise linear model while adding only ~66 parameters.  
Failure signal: if dev accuracy does not exceed label-linear by ≥0.5% absolute, the extra complexity is not justified.
```

```python
"""label-cnn1d: tiny 1D CNN for 64-byte anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: input (64) -> norm -> Conv1D(8 filters, kernel=5, pad=2, ReLU) -> GlobalMaxPool -> Linear(2) -> logits.
Training: Adam, lr=1e-3, L2=1e-4, batch=64, epochs up to 100 with early stopping on last 20% tuning split.
Weights format (little-endian):
  int32 magic=0x434E4E31, d=64, F=8, K=5, C=2
  float32 conv_w[F][K], conv_b[F], lin_w[F][C], lin_b[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, MAX_EPOCHS = 1e-3, 1e-4, 64, 100
PATIENCE = 10
MAGIC = 0x434E4E31  # 'CNN1'
F, K, C = 8, 5, 2
D = 64  # fixed by task


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def normalize(x):  # x: uint8 [N,64] -> float32 [N,64] in [-1,1]
    return (x.astype(np.float32) - 128.0) / 128.0


def he_init(fan_in, fan_out, rng):
    return (rng.uniform(-1, 1, (fan_in, fan_out)) * math.sqrt(6.0 / fan_in)).astype(np.float32)


def softmax_cross_entropy(logits, y):
    # logits [B,C], y [B] int
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
    probs[np.arange(len(y)), y] -= 1.0
    grad = probs / len(y)
    return loss, grad.astype(np.float32)


def forward(x, params, training=True):
    # x [B,64]
    conv_w, conv_b, lin_w, lin_b = params
    B = x.shape[0]
    # conv: pad=2, stride=1 -> output [B,64,F]
    # We'll implement as im2col for simplicity (small sizes)
    x_pad = np.pad(x, ((0,0),(2,2)), mode='constant')  # [B,68]
    # im2col: [B,64,5]
    cols = np.lib.stride_tricks.sliding_window_view(x_pad, K, axis=1)  # [B,64,5]
    # conv: [B,64,F] = cols @ conv_w.T + conv_b
    conv_out = np.einsum('bpk,kf->bpf', cols, conv_w) + conv_b  # [B,64,F]
    relu_out = np.maximum(conv_out, 0)
    # global max pool over time -> [B,F]
    pool_out = relu_out.max(axis=1)
    # linear
    logits = pool_out @ lin_w + lin_b  # [B,C]
    return logits, (cols, conv_out, relu_out, pool_out) if training else None


def backward(grad_logits, cache, params, x):
    conv_w, conv_b, lin_w, lin_b = params
    cols, conv_out, relu_out, pool_out = cache
    B = x.shape[0]
    # linear grad
    grad_lin_w = pool_out.T @ grad_logits  # [F,C]
    grad_lin_b = grad_logits.sum(axis=0)   # [C]
    grad_pool = grad_logits @ lin_w.T      # [B,F]
    # max pool grad: route to max positions
    grad_relu = np.zeros_like(relu_out)    # [B,64,F]
    max_idx = np.argmax(relu_out, axis=1)  # [B,F]
    for b in range(B):
        for f in range(F):
            grad_relu[b, max_idx[b, f], f] = grad_pool[b, f]
    # ReLU grad
    grad_conv = grad_relu * (conv_out > 0)
    # conv grad
    grad_conv_w = np.einsum('bpk,bpf->kf', cols, grad_conv)  # [K,F]
    grad_conv_b = grad_conv.sum(axis=(0,1))                  # [F]
    # no need grad_input
    return grad_conv_w.astype(np.float32), grad_conv_b.astype(np.float32), \
           grad_lin_w.astype(np.float32), grad_lin_b.astype(np.float32)


def adam_step(params, grads, state, t, lr, beta1=0.9, beta2=0.999, eps=1e-8):
    new_params = []
    new_state = []
    for p, g, (m, v) in zip(params, grads, state):
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * (g * g)
        m_hat = m / (1 - beta1 ** t)
        v_hat = v / (1 - beta2 ** t)
        p = p - lr * m_hat / (np.sqrt(v_hat) + eps)
        new_params.append(p)
        new_state.append((m, v))
    return new_params, new_state


def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D and card["classes"] == C
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_bytes.shape[0]
    # split: last 20% for tuning
    split = int(0.8 * N)
    X_tr, y_tr = X_bytes[:split], y[:split]
    X_val, y_val = X_bytes[split:], y[split:]
    X_tr_n = normalize(X_tr)
    X_val_n = normalize(X_val)

    rng = np.random.default_rng(SEED)
    # init params
    conv_w = he_init(K, F, rng)
    conv_b = np.zeros(F, np.float32)
    lin_w = he_init(F, C, rng)
    lin_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    best_val_acc = -1.0
    best_params = None
    best_epoch = 0
    patience_cnt = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        # shuffle
        order = rng.permutation(len(X_tr_n))
        for s in range(0, len(X_tr_n), BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_tr_n[idx], y_tr[idx]
            logits, cache = forward(xb, params)
            loss, grad_logits = softmax_cross_entropy(logits, yb)
            grads = backward(grad_logits, cache, params, xb)
            # add L2
            for i, (p, g) in enumerate(zip(params, grads)):
                if i in (0, 2):  # weights only
                    grads[i] = g + L2 * p
            t = epoch  # simple global step
            params, state = adam_step(params, grads, state, t, LR)

        # validation
        val_logits, _ = forward(X_val_n, params, training=False)
        val_acc = accuracy(val_logits, y_val)
        if val_acc > best_val_acc + 1e-6:
            best_val_acc = val_acc
            best_params = [p.copy() for p in params]
            best_epoch = epoch
            patience_cnt = 0
        else:
            patience_cnt += 1
            if patience_cnt >= PATIENCE:
                break

    # retrain on full data for best_epoch epochs (or just use best_params? Contract: train on all of train after choosing settings on tuning split.
    # We'll retrain on full data for best_epoch epochs to be safe.
    X_full_n = normalize(X_bytes)
    params = [he_init(K, F, rng), np.zeros(F, np.float32), he_init(F, C, rng), np.zeros(C, np.float32)]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    for epoch in range(1, best_epoch + 1):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X_full_n[idx], y[idx]
            logits, cache = forward(xb, params)
            loss, grad_logits = softmax_cross_entropy(logits, yb)
            grads = backward(grad_logits, cache, params, xb)
            for i, (p, g) in enumerate(zip(params, grads)):
                if i in (0, 2):
                    grads[i] = g + L2 * p
            params, state = adam_step(params, grads, state, epoch, LR)

    # save weights
    conv_w, conv_b, lin_w, lin_b = params
    # flatten in order: conv_w[F,K] row-major, conv_b[F], lin_w[F,C] row-major, lin_b[C]
    buf = struct.pack("<5i", MAGIC, D, F, K, C)
    buf += conv_w.astype("<f4").tobytes()
    buf += conv_b.astype("<f4").tobytes()
    buf += lin_w.astype("<f4").tobytes()
    buf += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(buf)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int D = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (D != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + (size_t)(F*K + F + F*C + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += F*K;
    const float *conv_b = p; p += F;
    const float *lin_w  = p; p += F*C;
    const float *lin_b  = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xpad = malloc((D + 4) * sizeof(float));  // padded input
    float *conv_out = malloc(D * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        // normalize to [-1,1] and pad
        for (int j = 0; j < D; j++) xpad[j+2] = (xi[j] - 128.0f) / 128.0f;
        xpad[0] = xpad[1] = xpad[D+2] = xpad[D+3] = 0.0f;

        // convolution
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < D; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) sum += xpad[t + kk] * w[kk];
                conv_out[t * F + f] = sum > 0.0f ? sum : 0.0f;  // ReLU
            }
        }
        // global max pool
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int t = 0; t < D; t++) {
                float v = conv_out[t * F + f];
                if (v > mx) mx = v;
            }
            pool_out[f] = mx;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * lin_w[f * C + c];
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