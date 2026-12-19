```hypothesis
The anomaly detection task involves temporal patterns (spikes, level shifts, frequency changes) in 64-sample sinusoids. A small 1D convolutional network with global max pooling can detect local anomalies (spikes) and global changes (level/frequency) more effectively than a linear model on raw bytes, while adding minimal compute (8 filters × kernel 3). If dev accuracy does not exceed label-linear by at least 1%, the convolutional inductive bias is not helping.
```
```python
"""label-conv1d: 1D conv + global max pooling for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position z-score -> 8 filters kernel 3 -> ReLU -> global max pool -> linear(2).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=100."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-4, 64, 100
NUM_FILTERS, KERNEL_SIZE = 8, 3
MAGIC = 0x434E5631  # 'CNV1' little-endian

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
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 2 and NUM_FILTERS == 8 and KERNEL_SIZE == 3

    rng = np.random.default_rng(SEED)

    # Per-position z-score
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z = ((X - mean) / std).astype(np.float32)  # (n, d)

    # Initialize weights
    fan_in = KERNEL_SIZE
    W_conv = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    fan_in_lin = NUM_FILTERS
    W_lin = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * math.sqrt(6.0 / fan_in_lin)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Precompute sliding windows for convolution (valid padding)
    # Z shape (n, d) -> windows (n, d-K+1, K)
    from numpy.lib.stride_tricks import sliding_window_view
    Z_win = sliding_window_view(Z, KERNEL_SIZE, axis=1)  # (n, 62, 3)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z_win = Z_win[idx]          # (b, 62, 3)
            yy = y[idx]                 # (b,)
            bsize = len(yy)

            # Forward
            # Conv: (b, 62, 3) @ (8, 3)^T -> (b, 62, 8) + bias
            conv = np.einsum('bij,fj->bif', z_win, W_conv) + b_conv  # (b, 62, 8)
            h = np.maximum(conv, 0)                                  # ReLU
            # Global max pooling over time (axis=1)
            max_vals = h.max(axis=1)                                 # (b, 8)
            max_pos = h.argmax(axis=1)                               # (b, 8)
            logits = max_vals @ W_lin + b_lin                        # (b, 2)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsize), yy] -= 1.0
            dlogits = probs / bsize                                  # (b, 2)

            # Backward linear
            dW_lin = max_vals.T @ dlogits + L2 * W_lin
            db_lin = dlogits.sum(axis=0)
            dmax_vals = dlogits @ W_lin.T                            # (b, 8)

            # Backward max pooling
            dh = np.zeros_like(h)
            for f in range(NUM_FILTERS):
                rows = np.arange(bsize)
                cols = max_pos[:, f]
                dh[rows, cols, f] = dmax_vals[rows, f]

            # Backward ReLU
            dconv = dh * (conv > 0)

            # Backward conv
            # dW_conv: sum over batch and time of dconv[b, t, f] * z_win[b, t, :]
            dW_conv = np.einsum('bif,bij->fj', dconv, z_win) + L2 * W_conv
            db_conv = dconv.sum(axis=(0, 1))

            grads = [dW_conv, db_conv, dW_lin, db_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Header: magic, d, num_filters, kernel_size, C
    header = struct.pack("<5i", MAGIC, d, NUM_FILTERS, KERNEL_SIZE, C)
    # Floats: mean[d], std[d], W_conv[F,K], b_conv[F], W_lin[F,C], b_lin[C]
    out = bytearray()
    out += header
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * 1D conv (8 filters, kernel 3) + global max pool + linear(2).
 * Weights format: int32 magic(0x434E5631), d, F, K, C; float32 mean[d], std[d], W_conv[F][K], b_conv[F], W_lin[F][C], b_lin[C]. */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (2*d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[64];
    float conv_out[62];
    float max_vals[8];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution + ReLU + global max pool per filter
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t <= d - K; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += z[t + kk] * W_conv[f * K + kk];
                }
                if (sum > maxv) maxv = sum;
            }
            max_vals[f] = maxv > 0 ? maxv : 0; // ReLU
        }

        // Linear layer
        float scores[2] = {b_lin[0], b_lin[1]};
        for (int f = 0; f < F; f++) {
            scores[0] += max_vals[f] * W_lin[f * C + 0];
            scores[1] += max_vals[f] * W_lin[f * C + 1];
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```