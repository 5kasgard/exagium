```hypothesis
Family: label-cnn1d (1D CNN with two conv layers + global average pooling). The 64-sample windows are time series where anomalies (spikes, level shifts, frequency changes) manifest as local temporal patterns. A 1D CNN preserves locality and learns translation-invariant detectors for these patterns, unlike per-byte linear models. Two 5-tap conv layers (16 channels each) with ReLU and global average pooling yield ~1.4K params. Expect >5% absolute accuracy gain over label-linear at ~2x inference cost. Failure: dev accuracy ≤ label-linear + 1%.
```

```python
"""label-cnn1d: 1D CNN for fixed-byte label tasks. Two conv layers (16 ch, k=5, pad=2) + ReLU,
global average pool, linear. Per-position z-score normalization. Adam lr=3e-3, L2=1e-4, batch=64,
epochs=min(100, ceil(600000/n)). Deterministic (seed=1). Exports: magic, d, C, F, K; float32
norm_mean[d], norm_std[d]; W1[F,K], b1[F]; W2[F,F*K], b2[F]; W3[F,C], b3[C]."""
import json, math, struct, sys

import numpy as np

F = 16          # filters per conv layer
K = 5           # kernel size
PAD = K // 2    # padding to keep length
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

MAGIC = 0x434E4E31  # 'CNN1' little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, k, pad):
    """x: (n, d, c_in) -> (n, d, c_in*k) with zero padding."""
    n, d, c_in = x.shape
    x_pad = np.pad(x, ((0, 0), (pad, pad), (0, 0)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(x_pad, (k, c_in), axis=(1, 2))
    # cols: (n, d, 1, k, c_in) -> (n, d, k*c_in)
    return cols.reshape(n, d, k * c_in)


def conv1d_forward(x, w, b):
    """x: (n, d, c_in), w: (c_out, c_in*k), b: (c_out,) -> (n, d, c_out)"""
    n, d, c_in = x.shape
    c_out = w.shape[0]
    k = w.shape[1] // c_in
    pad = k // 2
    x_col = im2col(x, k, pad)          # (n, d, c_in*k)
    out = x_col @ w.T + b              # (n, d, c_out)
    return out


def conv1d_backward(dout, x, w):
    """dout: (n, d, c_out), x: (n, d, c_in), w: (c_out, c_in*k)
       returns dx (n, d, c_in), dw (c_out, c_in*k), db (c_out,)"""
    n, d, c_in = x.shape
    c_out = w.shape[0]
    k = w.shape[1] // c_in
    pad = k // 2
    x_col = im2col(x, k, pad)          # (n, d, c_in*k)
    # dw = dout^T @ x_col  -> (c_out, c_in*k)
    dw = np.einsum('ndo,ndi->oi', dout, x_col)
    db = dout.sum(axis=(0, 1))
    # dx_col = dout @ w  -> (n, d, c_in*k)
    dx_col = dout @ w
    # col2im: scatter-add dx_col back to dx with padding
    dx_pad = np.zeros((n, d + 2 * pad, c_in), dtype=np.float32)
    # For each output position i, dx_col[:, i, :] contributes to dx_pad[:, i:i+k, :]
    for i in range(d):
        dx_pad[:, i:i + k, :] += dx_col[:, i, :].reshape(n, k, c_in)
    dx = dx_pad[:, pad:pad + d, :]
    return dx, dw, db


def relu_forward(x):
    return np.maximum(x, 0), (x > 0)


def relu_backward(dout, mask):
    return dout * mask


def gap_forward(x):
    """x: (n, d, c) -> (n, c)"""
    return x.mean(axis=1)


def gap_backward(dout, d):
    """dout: (n, c) -> (n, d, c)"""
    return np.repeat(dout[:, None, :] / d, d, axis=1)


def linear_forward(x, w, b):
    return x @ w + b, (x, w, b)


def linear_backward(dout, cache):
    x, w, _ = cache
    dx = dout @ w.T
    dw = x.T @ dout
    db = dout.sum(axis=0)
    return dx, dw, db


def softmax_ce_forward(logits, y):
    """logits: (n, C), y: (n,) -> loss, probs"""
    logits = logits - logits.max(axis=1, keepdims=True)
    exp_logits = np.exp(logits)
    probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    n = logits.shape[0]
    loss = -np.log(probs[np.arange(n), y] + 1e-12).mean()
    return loss, probs


def softmax_ce_backward(probs, y):
    n = probs.shape[0]
    grad = probs.copy()
    grad[np.arange(n), y] -= 1.0
    return grad / n


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Per-position normalization (z-score)
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std
    # Add channel dim: (n, d, 1)
    X_norm = X_norm[:, :, None]

    # Initialize weights
    # Conv1: in_ch=1, out_ch=F, kernel=K -> W1: (F, K)
    W1 = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b1 = np.zeros(F, np.float32)
    # Conv2: in_ch=F, out_ch=F, kernel=K -> W2: (F, F*K)
    W2 = (rng.uniform(-1, 1, (F, F * K)) * math.sqrt(6.0 / (F * K))).astype(np.float32)
    b2 = np.zeros(F, np.float32)
    # Linear: in=F, out=C -> W3: (F, C)
    W3 = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]
            yy = y[idx]

            # Forward
            c1_out = conv1d_forward(x, W1, b1)
            c1_relu, c1_mask = relu_forward(c1_out)
            c2_out = conv1d_forward(c1_relu, W2, b2)
            c2_relu, c2_mask = relu_forward(c2_out)
            gap_out = gap_forward(c2_relu)
            logits, lin_cache = linear_forward(gap_out, W3, b3)
            loss, probs = softmax_ce_forward(logits, yy)

            # Backward
            grad = softmax_ce_backward(probs, yy)
            dx3, dW3, db3 = linear_backward(grad, lin_cache)
            dx_gap = gap_backward(dx3, d)
            dx2_relu = relu_backward(dx_gap, c2_mask)
            dx2, dW2, db2 = conv1d_backward(dx2_relu, c1_relu, W2)
            dx1_relu = relu_backward(dx2, c1_mask)
            dx1, dW1, db1 = conv1d_backward(dx1_relu, x, W1)

            grads = [dW1, db1, dW2, db2, dW3, db3]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                # L2 weight decay (only on weights, not biases)
                if i in (0, 2, 4):  # W1, W2, W3
                    p -= LR * L2 * p

    # Export weights
    # Format: magic, d, C, F, K; mean[d], std[d]; W1[F,K], b1[F]; W2[F,F*K], b2[F]; W3[F,C], b3[C]
    header = struct.pack("<5i", MAGIC, d, C, F, K)
    out = header
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    out += W3.astype("<f4").tobytes()
    out += b3.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * 1D CNN: per-pos z-score -> conv1d(1->F,k=5,pad=2) -> ReLU -> conv1d(F->F,k=5,pad=2) -> ReLU
 * -> global avg pool -> linear(F->C). Output: argmax class (1 byte per record). */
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
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    int PAD = K / 2;
    if (C < 1 || C > 256 || F < 1 || K < 1 || K > d || d != 64) { fprintf(stderr, "bad header dims\n"); return 3; }

    size_t expected = 20 + (size_t)d * 2 * 4 + (size_t)F * K * 4 + (size_t)F * 4 +
                      (size_t)F * F * K * 4 + (size_t)F * 4 + (size_t)F * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W1 = std + d;
    const float *b1 = W1 + (size_t)F * K;
    const float *W2 = b1 + F;
    const float *b2 = W2 + (size_t)F * F * K;
    const float *W3 = b2 + F;
    const float *b3 = W3 + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *in_buf = malloc(sizeof(float) * d);
    float *c1_out = malloc(sizeof(float) * d * F);
    float *c2_out = malloc(sizeof(float) * d * F);
    float *gap_out = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);
    float *tmp = malloc(sizeof(float) * F * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize: (x - mean) / std
        for (int j = 0; j < d; j++) {
            in_buf[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1: in_ch=1, out_ch=F, kernel=K, pad=PAD
        for (int fj = 0; fj < F; fj++) {
            const float *w = W1 + fj * K;
            float bias = b1[fj];
            for (int t = 0; t < d; t++) {
                float acc = bias;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - PAD + kk;
                    if (idx >= 0 && idx < d) {
                        acc += in_buf[idx] * w[kk];
                    }
                }
                c1_out[t * F + fj] = acc > 0 ? acc : 0; // ReLU fused
            }
        }

        // Conv2: in_ch=F, out_ch=F, kernel=K, pad=PAD
        for (int fj = 0; fj < F; fj++) {
            const float *w = W2 + fj * F * K;
            float bias = b2[fj];
            for (int t = 0; t < d; t++) {
                float acc = bias;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - PAD + kk;
                    if (idx >= 0 && idx < d) {
                        const float *src = c1_out + idx * F;
                        for (int fi = 0; fi < F; fi++) {
                            acc += src[fi] * w[fi * K + kk];
                        }
                    }
                }
                c2_out[t * F + fj] = acc > 0 ? acc : 0; // ReLU fused
            }
        }

        // Global average pool
        for (int fj = 0; fj < F; fj++) {
            float sum = 0;
            for (int t = 0; t < d; t++) {
                sum += c2_out[t * F + fj];
            }
            gap_out[fj] = sum / d;
        }

        // Linear: F -> C
        for (int c = 0; c < C; c++) {
            float acc = b3[c];
            for (int fj = 0; fj < F; fj++) {
                acc += gap_out[fj] * W3[fj * C + c];
            }
            logits[c] = acc;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(in_buf); free(c1_out); free(c2_out); free(gap_out); free(logits); free(tmp);
    free(wbuf); if (x) free(x);
    return 0;
}
```