```hypothesis
We propose label-cnn1d: a tiny 1D CNN with 8 filters of width 3, ReLU, global max pooling, and a linear head. The sinusoidal anomalies (spikes, level shifts, frequency changes) create local patterns that convolution can capture better than per-position linear weights. If dev accuracy does not exceed label-linear by at least 0.5%, the family fails.
```
```python
"""label-cnn1d: tiny 1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-scoring -> Conv1D(8 filters, kernel=3, stride=1) -> ReLU -> GlobalMaxPool -> Linear(2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic seed=1."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
N_FILTERS, KERNEL_SIZE = 8, 3
MAGIC = 0x434E4E31  # 'CNN1'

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
    C = card["classes"]
    n, d = X_bytes.shape
    assert d == 64 and C == 2 and N_FILTERS == 8 and KERNEL_SIZE == 3

    rng = np.random.default_rng(SEED)

    # Per-position z-scoring
    mu = X_bytes.mean(axis=0).astype(np.float32)
    sigma = X_bytes.std(axis=0).astype(np.float32)
    sigma[sigma == 0] = 1.0
    X = ((X_bytes.astype(np.float32) - mu) / sigma)  # (n, 64)

    # Parameters
    conv_W = rng.uniform(-1, 1, (N_FILTERS, KERNEL_SIZE)).astype(np.float32) * math.sqrt(6.0 / KERNEL_SIZE)
    conv_b = np.zeros(N_FILTERS, np.float32)
    linear_W = rng.uniform(-1, 1, (N_FILTERS, C)).astype(np.float32) * math.sqrt(6.0 / N_FILTERS)
    linear_b = np.zeros(C, np.float32)
    params = [conv_W, conv_b, linear_W, linear_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    pool_len = d - KERNEL_SIZE + 1  # 62

    def forward_batch(xb):
        """xb: (b, 64) -> scores (b, 2), and cache for backward"""
        b = xb.shape[0]
        # Conv: (b, 8, 62)
        conv_out = np.empty((b, N_FILTERS, pool_len), np.float32)
        for f in range(N_FILTERS):
            for p in range(pool_len):
                conv_out[:, f, p] = (xb[:, p:p+KERNEL_SIZE] * conv_W[f]).sum(axis=1) + conv_b[f]
        relu_out = np.maximum(conv_out, 0)
        # Global max pool + argmax
        pool_out = relu_out.max(axis=2)          # (b, 8)
        pool_argmax = relu_out.argmax(axis=2)    # (b, 8)
        scores = pool_out @ linear_W + linear_b  # (b, 2)
        return scores, (conv_out, relu_out, pool_out, pool_argmax)

    def loss_and_grad(xb, yb):
        b = xb.shape[0]
        scores, cache = forward_batch(xb)
        conv_out, relu_out, pool_out, pool_argmax = cache
        # Softmax + cross-entropy
        max_s = scores.max(axis=1, keepdims=True)
        exp_s = np.exp(scores - max_s)
        probs = exp_s / exp_s.sum(axis=1, keepdims=True)
        probs[np.arange(b), yb] -= 1.0
        d_scores = probs / b
        # Linear grad
        d_linear_W = pool_out.T @ d_scores
        d_linear_b = d_scores.sum(axis=0)
        d_pool = d_scores @ linear_W.T  # (b, 8)
        # Max pool grad
        d_relu = np.zeros_like(relu_out)
        for f in range(N_FILTERS):
            d_relu[np.arange(b), f, pool_argmax[:, f]] = d_pool[:, f]
        # ReLU grad
        d_conv = d_relu * (conv_out > 0)
        # Conv grad
        d_conv_W = np.zeros_like(conv_W)
        d_conv_b = np.zeros_like(conv_b)
        for f in range(N_FILTERS):
            for k in range(KERNEL_SIZE):
                # d_conv_W[f, k] = sum_{batch, pos} d_conv[:, f, pos] * xb[:, pos+k]
                d_conv_W[f, k] = (d_conv[:, f, :] * xb[:, k:k+pool_len]).sum()
            d_conv_b[f] = d_conv[:, f, :].sum()
        # L2 regularization
        d_conv_W += L2 * conv_W
        d_linear_W += L2 * linear_W
        grads = [d_conv_W, d_conv_b, d_linear_W, d_linear_b]
        loss = -np.log(np.maximum(probs[np.arange(b), yb], 1e-12)).mean()
        return loss, grads

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        epoch_loss = 0.0
        batches = 0
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            loss, grads = loss_and_grad(xb, yb)
            epoch_loss += loss * len(idx)
            batches += 1
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
        # print(f"epoch {epoch+1} loss {epoch_loss/n:.4f}", file=sys.stderr)

    # Export weights
    # Header: magic, d, n_filters, kernel_size, C
    header = struct.pack("<5i", MAGIC, d, N_FILTERS, KERNEL_SIZE, C)
    body = (
        mu.astype("<f4").tobytes() +
        sigma.astype("<f4").tobytes() +
        conv_W.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        linear_W.astype("<f4").tobytes() +
        linear_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], n_filters = hd[2], kernel = hd[3], C = hd[4];
    if (d != 64 || n_filters != 8 || kernel != 3 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    int pool_len = d - kernel + 1;  // 62
    size_t expected = 20 + 4L * (d * 2 + n_filters * kernel + n_filters + n_filters * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mu = ptr; ptr += d;
    const float *sigma = ptr; ptr += d;
    const float *conv_W = ptr; ptr += n_filters * kernel;
    const float *conv_b = ptr; ptr += n_filters;
    const float *linear_W = ptr; ptr += n_filters * C;
    const float *linear_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float norm[64];
    float conv_out[8][62];
    float pool_out[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) norm[j] = (xi[j] - mu[j]) / sigma[j];
        // Conv + ReLU + max pool
        for (int f = 0; f < n_filters; f++) {
            float maxv = -1e30f;
            for (int p = 0; p < pool_len; p++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < kernel; kk++) sum += norm[p + kk] * conv_W[f * kernel + kk];
                float v = sum > 0 ? sum : 0;
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv;
        }
        // Linear
        for (int c = 0; c < C; c++) {
            float sum = linear_b[c];
            for (int f = 0; f < n_filters; f++) sum += pool_out[f] * linear_W[f * C + c];
            scores[c] = sum;
        }
        // Argmax
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```