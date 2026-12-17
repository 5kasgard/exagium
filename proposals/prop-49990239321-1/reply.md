```hypothesis
Family: label-conv1d (1D convolutional network with global max pooling)
Why: The anomalies are local temporal patterns (spike, level shift, frequency change) in 64-sample windows. A small 1D convolution (16 filters, kernel 3) captures these motifs; global max pooling gives translation invariance and a fixed 16-d representation for a tiny linear head. The model has ~100 parameters, trains fast, and inference is a few thousand FLOPs per item.
Failure: Dev accuracy ≤ label-linear, or instructions/item significantly higher without accuracy gain.
```

```python
"""label-conv1d: 1D convolutional anomaly detector for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input (64,) -> normalize to [-1,1] -> Conv1d(1,16,k=3,pad=1) -> ReLU
-> GlobalMaxPool -> Linear(16,2). Trained with Adam (lr=1e-3, L2=1e-4, batch=64, epochs≤100).
Exported weights: magic 0x434E5631, d, C, F, K; float32 conv_w[F*K], conv_b[F], fc_w[C*F], fc_b[C]."""
import json, math, struct, sys

import numpy as np

F, K = 16, 3          # filters, kernel size
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, kernel_size):          # x: (N, 1, L) -> (N*L, kernel_size)
    N, _, L = x.shape
    pad = kernel_size // 2
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(xp, kernel_size, axis=2)  # (N,1,L,K)
    return cols.transpose(0, 2, 1, 3).reshape(N * L, kernel_size)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]                     # 64
    rng = np.random.default_rng(SEED)

    # Normalize to [-1, 1]
    Xf = (X.astype(np.float32) - 127.5) / 127.5
    Xf = Xf[:, None, :]                # (N, 1, d)

    # Parameters
    W_conv = (rng.uniform(-1, 1, (F, 1, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_fc = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # Precompute im2col matrix for speed (fixed input length)
    col = im2col(Xf, K)                # (N*d, K)
    col = col.reshape(X.shape[0], d, K)  # (N, d, K)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / X.shape[0]))):
        order = rng.permutation(X.shape[0])
        for s in range(0, X.shape[0], BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xf[idx], y[idx]
            col_b = col[idx]           # (B, d, K)

            # Forward
            conv_out = np.einsum('bdk,fk->bfd', col_b, W_conv[:, 0]) + b_conv  # (B, F, d)
            relu = np.maximum(conv_out, 0)
            pool = relu.max(axis=2)    # (B, F)
            logits = pool @ W_fc.T + b_fc  # (B, C)

            # Softmax + CE gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = probs / len(yb)  # (B, C)

            # Backprop
            grad_W_fc = grad_logits.T @ pool + L2 * W_fc
            grad_b_fc = grad_logits.sum(0)
            grad_pool = grad_logits @ W_fc  # (B, F)

            # Max-pooling backprop (route gradient to max positions)
            max_idx = relu.argmax(axis=2)   # (B, F)
            grad_relu = np.zeros_like(relu)
            for b in range(len(yb)):
                for f in range(F):
                    grad_relu[b, f, max_idx[b, f]] = grad_pool[b, f]

            grad_conv = grad_relu * (conv_out > 0)
            # grad_W_conv: (F, K) from (B, F, d) and (B, d, K)
            grad_W_conv = np.einsum('bfd,bdk->fk', grad_conv, col_b) + L2 * W_conv[:, 0]
            grad_b_conv = grad_conv.sum(axis=(0, 2))

            grads = [grad_W_conv[:, None, :], grad_b_conv, grad_W_fc, grad_b_fc]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    magic = 0x434E5631
    out = struct.pack("<5i", magic, d, C, F, K)
    out += W_conv[:, 0].astype("<f4").tobytes()   # (F, K)
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()           # (C, F)
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: one byte class (0/1). */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (C != 2 || d != 64 || F != 16 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (F * K + F + C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *conv_w = (const float *)(hd + 5);
    const float *conv_b = conv_w + F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_f[64], conv_out[16][64], pool[16], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize to [-1,1]
        for (int t = 0; t < d; t++) in_f[t] = (xi[t] - 127.5f) / 127.5f;

        // Conv1d: 16 filters, kernel 3, padding 1 (valid indices 0..63)
        for (int f = 0; f < F; f++) {
            const float *kw = conv_w + f * K;
            float bias = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1; // kernel centered
                    if (idx >= 0 && idx < d) sum += in_f[idx] * kw[kk];
                }
                conv_out[f][t] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f][0];
            for (int t = 1; t < d; t++) if (conv_out[f][t] > mx) mx = conv_out[f][t];
            pool[f] = mx;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            const float *w = fc_w + c * F;
            for (int f = 0; f < F; f++) sum += pool[f] * w[f];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```