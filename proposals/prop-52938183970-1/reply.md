```hypothesis
Family: label-conv1d. A 1D convolution (kernel=3, 16 filters) on per-position z-scored bytes, ReLU, global max-pool, linear classifier. Anomalies (spikes, level shifts, frequency changes) create local or spectral patterns that convolutions capture better than per-position linear models. If dev accuracy does not exceed label-linear by ≥0.5%, the extra complexity is not justified.
```

```python
"""label-conv1d: 1D CNN for fixed-size ordinal byte sequences.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1D(16 filters, kernel=3, valid) -> ReLU -> GlobalMaxPool -> Linear(2).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=50. Hyperparameters chosen on last 20% of train.in (tuning split).
Weights format: magic(0x434E4E31), d, C, F, K, mean[d], std[d], W_conv[F][K], b_conv[F], W_fc[F][C], b_fc[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 50
KERNEL = 3
FILTERS = 16
MAGIC = 0x434E4E31  # "CNN1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # tuning split: last 20% by file order
    split = int(0.8 * n)
    X_tr, X_va = X[:split], X[split:]
    y_tr, y_va = y[:split], y[split:]

    # per-position z-score on training split
    rng = np.random.default_rng(SEED)
    mean = X_tr.mean(axis=0).astype(np.float32)
    std = X_tr.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0

    def normalize(X_part):
        return ((X_part.astype(np.float32) - mean) / std).astype(np.float32)

    Z_tr = normalize(X_tr)
    Z_va = normalize(X_va)

    # Conv1D: input (n, d, 1) -> (n, d-K+1, F)
    # We'll implement as matrix multiplication for speed
    d_out = d - KERNEL + 1
    # im2col: each row is a flattened window of size KERNEL
    def im2col(Z):
        n, d = Z.shape
        col = np.lib.stride_tricks.sliding_window_view(Z, KERNEL, axis=1)  # (n, d_out, KERNEL)
        return col.reshape(-1, KERNEL)

    col_tr = im2col(Z_tr)  # (n_tr * d_out, KERNEL)
    col_va = im2col(Z_va)

    # Repeat labels for each window position
    y_tr_rep = np.repeat(y_tr, d_out)
    y_va_rep = np.repeat(y_va, d_out)

    # Initialize weights
    W_conv = (rng.normal(0, math.sqrt(2.0 / KERNEL), (FILTERS, KERNEL))).astype(np.float32)
    b_conv = np.zeros(FILTERS, np.float32)
    W_fc = (rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, C))).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(col):
        # col: (N, KERNEL)
        h = col @ W_conv.T + b_conv  # (N, F)
        h = np.maximum(h, 0)         # ReLU
        # global max pool over windows: we need to reshape to (n, d_out, F) and max over d_out
        # But we have flattened windows; we'll do max pool after forwarding all windows for each sample.
        return h

    def loss_grad(h_pool, y_batch):
        # h_pool: (n_batch, F)
        scores = h_pool @ W_fc + b_fc  # (n_batch, C)
        scores -= scores.max(axis=1, keepdims=True)
        exp_scores = np.exp(scores)
        probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_batch)), y_batch] -= 1.0
        grad_scores = probs / len(y_batch)  # (n_batch, C)
        grad_W_fc = h_pool.T @ grad_scores + L2 * W_fc
        grad_b_fc = grad_scores.sum(axis=0)
        grad_h_pool = grad_scores @ W_fc.T  # (n_batch, F)
        return grad_h_pool, grad_W_fc, grad_b_fc

    def max_pool_backward(grad_h_pool, h_conv, col):
        # h_conv: (N, F) after ReLU, col: (N, KERNEL) but N = n_batch * d_out
        # We need to route gradient only to the max positions per sample per filter.
        # Reshape h_conv to (n_batch, d_out, F)
        n_batch = grad_h_pool.shape[0]
        h_conv_reshaped = h_conv.reshape(n_batch, d_out, FILTERS)
        grad_h_conv = np.zeros_like(h_conv)
        for i in range(n_batch):
            for f in range(FILTERS):
                max_idx = np.argmax(h_conv_reshaped[i, :, f])
                grad_h_conv[i * d_out + max_idx, f] = grad_h_pool[i, f]
        # Now backprop through ReLU and linear conv
        grad_h_conv[h_conv <= 0] = 0  # ReLU grad
        grad_W_conv = grad_h_conv.T @ col + L2 * W_conv
        grad_b_conv = grad_h_conv.sum(axis=0)
        return grad_W_conv, grad_b_conv

    n_tr = Z_tr.shape[0]
    for epoch in range(EPOCHS):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            z_batch = Z_tr[idx]  # (B, d)
            y_batch = y_tr[idx]
            # im2col for this batch
            col_batch = im2col(z_batch)  # (B*d_out, KERNEL)
            # forward conv
            h_conv = col_batch @ W_conv.T + b_conv
            h_relu = np.maximum(h_conv, 0)
            # max pool per sample
            h_pool = h_relu.reshape(BATCH, d_out, FILTERS).max(axis=1)  # (B, F)
            # loss and grad on fc
            grad_h_pool, grad_W_fc, grad_b_fc = loss_grad(h_pool, y_batch)
            # backprop through max pool and conv
            grad_W_conv, grad_b_conv = max_pool_backward(grad_h_pool, h_relu, col_batch)
            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # After training, write weights
    # Validate on tuning split (optional)
    # Pack weights
    out = struct.pack("<5i", MAGIC, d, C, FILTERS, KERNEL)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (ordinal). Output: one byte class (0 or 1).
 * Weights: magic(0x434E4E31), d, C, F, K, mean[d], std[d], W_conv[F][K], b_conv[F], W_fc[F][C], b_fc[C] (float32 LE). */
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
    if (nw < 20 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (C != 2 || K != 3 || F != 16 || d != 64) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + (size_t)d * 4 * 2 + (size_t)F * K * 4 + (size_t)F * 4 + (size_t)F * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W_conv = (const float *)(std + d);
    const float *b_conv = W_conv + (size_t)F * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(d * sizeof(float));
    float *conv_out = malloc((d - K + 1) * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    int d_out = d - K + 1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mean[j]) / std[j];

        // convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K;
            float bf = b_conv[f];
            for (int p = 0; p < d_out; p++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) sum += norm[p + kk] * wf[kk];
                conv_out[p * F + f] = sum > 0 ? sum : 0;
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int p = 0; p < d_out; p++) {
                float v = conv_out[p * F + f];
                if (v > maxv) maxv = v;
            }
            pool[f] = maxv;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pool[f] * W_fc[f * C + c];
            scores[c] = sum;
        }

        unsigned char best = 0;
        if (scores[1] > scores[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```