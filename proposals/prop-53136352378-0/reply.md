```hypothesis
Family: label-cnn1d (small 1D CNN with global average pooling).
Why: The anomaly task involves 64-step time series where local patterns (spikes, level shifts, frequency changes) are discriminative. A tiny CNN with 8 filters of kernel 3 captures these local features cheaply, and global pooling yields translation-invariant summaries for a final linear layer. This should beat the linear baseline (0.9695) and approach the 0.9880 frontier at far lower cost than larger CNNs.
Failure signal: If dev accuracy stays ≤0.970 or inference cost exceeds 10k instructions/item, the family does not improve the frontier.
```

```python
"""label-cnn1d: 1D CNN (8 filters, kernel 3) + global average pooling + linear.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only. Uses last 20% of train.in for validation
to pick epoch count, then retrains on all 4000 rows."""
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
FILTERS = 8
KERNEL = 3
VAL_FRAC = 0.2

rng = np.random.default_rng(SEED)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, k):  # x: (N, L) -> (N*L, k) with zero padding
    N, L = x.shape
    pad = k // 2
    xp = np.pad(x, ((0,0),(pad,pad)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(xp, k, axis=1)  # (N, L, k)
    return cols.reshape(N*L, k)

def forward(x, params, training=False):
    # x: (N, d) normalized
    N, d = x.shape
    Wc, bc, Wf, bf = params
    # convolution
    cols = im2col(x, KERNEL)               # (N*d, KERNEL)
    conv = cols @ Wc + bc                  # (N*d, F)
    conv = conv.reshape(N, d, FILTERS)     # (N, d, F)
    relu = np.maximum(conv, 0)
    # global average pooling
    pool = relu.mean(axis=1)               # (N, F)
    # linear
    logits = pool @ Wf + bf                # (N, C)
    if training:
        return logits, (cols, conv, relu, pool)
    return logits

def loss_grad(logits, y):
    # softmax cross-entropy gradient
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N  # dL/dlogits

def backward(grad_logits, cache, params, x):
    Wc, bc, Wf, bf = params
    cols, conv, relu, pool = cache
    N, d = x.shape
    # linear grad
    grad_Wf = pool.T @ grad_logits          # (F, C)
    grad_bf = grad_logits.sum(axis=0)       # (C,)
    grad_pool = grad_logits @ Wf.T          # (N, F)
    # pooling grad (average over d)
    grad_relu = np.repeat(grad_pool[:, None, :] / d, d, axis=1)  # (N, d, F)
    # ReLU grad
    grad_conv = grad_relu * (conv > 0)
    grad_conv_flat = grad_conv.reshape(N*d, FILTERS)  # (N*d, F)
    # convolution grad
    grad_Wc = cols.T @ grad_conv_flat       # (KERNEL, F)
    grad_bc = grad_conv_flat.sum(axis=0)    # (F,)
    # input grad not needed
    return grad_Wc, grad_bc, grad_Wf, grad_bf

def adam_step(params, grads, state, t):
    new_params = []
    new_state = []
    for p, g, (m, v) in zip(params, grads, state):
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        m_hat = m / (1 - 0.9 ** t)
        v_hat = v / (1 - 0.999 ** t)
        p = p - LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        new_params.append(p)
        new_state.append((m, v))
    return new_params, new_state

def evaluate(x, y, params):
    logits = forward(x, params)
    pred = logits.argmax(axis=1)
    return (pred == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X_bytes.shape[0]

    # split: last 20% for validation
    val_size = int(n * VAL_FRAC)
    train_idx = np.arange(n - val_size)
    val_idx = np.arange(n - val_size, n)

    # normalization stats on train split only
    X_train = X_bytes[train_idx].astype(np.float32)
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0] = 1.0
    inv_std = 1.0 / std

    def normalize(X):
        return (X.astype(np.float32) - mean) * inv_std

    X_train_norm = normalize(X_train)
    y_train = y[train_idx]
    X_val_norm = normalize(X_bytes[val_idx])
    y_val = y[val_idx]

    # initialize parameters
    # Wc: (KERNEL, FILTERS), bc: (FILTERS,), Wf: (FILTERS, C), bf: (C,)
    Wc = (rng.normal(0, math.sqrt(2.0 / KERNEL), (KERNEL, FILTERS))).astype(np.float32)
    bc = np.zeros(FILTERS, np.float32)
    Wf = (rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, C))).astype(np.float32)
    bf = np.zeros(C, np.float32)
    params = [Wc, bc, Wf, bf]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    best_val_acc = -1.0
    best_epoch = 0
    best_params = None

    # training on train split with validation
    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(len(train_idx))
        for s in range(0, len(train_idx), BATCH):
            idx = order[s:s+BATCH]
            xb = X_train_norm[idx]
            yb = y_train[idx]
            logits, cache = forward(xb, params, training=True)
            grad_logits = loss_grad(logits, yb)
            grads = backward(grad_logits, cache, params, xb)
            # add L2
            grads = [g + L2 * p for g, p in zip(grads, params)]
            t = epoch  # simple global step
            params, state = adam_step(params, grads, state, t)

        val_acc = evaluate(X_val_norm, y_val, params)
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_params = [p.copy() for p in params]
        # print(f"Epoch {epoch}: val_acc={val_acc:.4f}")

    # retrain on all data for best_epoch epochs
    X_all_norm = normalize(X_bytes)
    params = [np.zeros_like(p) for p in best_params]  # re-initialize? No, we should retrain from scratch for exactly best_epoch epochs.
    # Actually we should re-initialize and train for best_epoch epochs on all data.
    Wc = (rng.normal(0, math.sqrt(2.0 / KERNEL), (KERNEL, FILTERS))).astype(np.float32)
    bc = np.zeros(FILTERS, np.float32)
    Wf = (rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, C))).astype(np.float32)
    bf = np.zeros(C, np.float32)
    params = [Wc, bc, Wf, bf]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    for epoch in range(1, best_epoch + 1):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X_all_norm[idx]
            yb = y[idx]
            logits, cache = forward(xb, params, training=True)
            grad_logits = loss_grad(logits, yb)
            grads = backward(grad_logits, cache, params, xb)
            grads = [g + L2 * p for g, p in zip(grads, params)]
            t = epoch
            params, state = adam_step(params, grads, state, t)

    # final params are in params
    Wc, bc, Wf, bf = params

    # write weights.bin
    # magic: 0x434E4E31 ('CNN1'), d, C, FILTERS, KERNEL
    # then mean[d], inv_std[d], Wc[KERNEL][FILTERS], bc[FILTERS], Wf[FILTERS][C], bf[C]
    # all float32 little-endian
    out = struct.pack("<5i", 0x434E4E31, d, C, FILTERS, KERNEL)
    out += mean.astype("<f4").tobytes()
    out += inv_std.astype("<f4").tobytes()
    out += Wc.astype("<f4").tobytes()
    out += bc.astype("<f4").tobytes()
    out += Wf.astype("<f4").tobytes()
    out += bf.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0 or 1). */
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
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    // expected size: header(5*4) + mean[d] + inv_std[d] + Wc[K*F] + bc[F] + Wf[F*C] + bf[C]
    long expected = 20L + 4L * (2L * d + (long)K * F + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 20);
    const float *inv_std = mean + d;
    const float *Wc = inv_std + d;
    const float *bc = Wc + (long)K * F;
    const float *Wf = bc + F;
    const float *bf = Wf + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) {
            in_norm[j] = (xi[j] - mean[j]) * inv_std[j];
        }
        // convolution with zero padding (same)
        // for each position p in 0..d-1, each filter f
        for (int f = 0; f < F; f++) {
            for (int p = 0; p < d; p++) {
                float sum = bc[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = p + kk - K/2; // K=3, K/2=1
                    if (idx >= 0 && idx < d) {
                        sum += in_norm[idx] * Wc[kk * F + f]; // Wc[K][F] row-major: kk*F + f
                    }
                }
                conv_out[p * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }
        // global average pooling
        for (int f = 0; f < F; f++) {
            float s = 0;
            for (int p = 0; p < d; p++) s += conv_out[p * F + f];
            pool[f] = s / d;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float s = bf[c];
            for (int f = 0; f < F; f++) s += pool[f] * Wf[f * C + c]; // Wf[F][C] row-major
            logits[c] = s;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```