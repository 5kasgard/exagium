```hypothesis
Family: label-cnn1d. A tiny 1D CNN (8 filters, kernel 3, global average pooling, linear) on per-position z-scored bytes.
Why: The anomalies (spike, level shift, frequency change) create local temporal patterns that a linear model on independent bytes cannot capture. A small CNN learns shift-invariant detectors for these patterns with minimal parameters.
Failure: If dev accuracy does not exceed label-linear by at least 0.5% (absolute), the added complexity is not justified.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1d(1->8, k=3, pad=1) -> ReLU -> GlobalAvgPool -> Linear(8->2).
Exported weights: magic 0x434E4E31, d, C, OC, KS; float32 mean[d], std[d], conv_W[OC*KS], conv_b[OC], fc_W[C*OC], fc_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
OUT_CHANNELS = 8
KERNEL_SIZE = 3
PADDING = 1  # same length

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def conv1d_forward(x, W, b):
    # x: (N, 1, T), W: (OC, 1, KS), b: (OC,)
    N, _, T = x.shape
    OC = W.shape[0]
    # Pad
    x_pad = np.pad(x, ((0,0),(0,0),(PADDING,PADDING)), mode='constant')
    # im2col via sliding window
    patches = np.lib.stride_tricks.sliding_window_view(x_pad[:,0,:], KERNEL_SIZE, axis=1)  # (N, T, KS)
    # (N, T, KS) @ (KS, OC) -> (N, T, OC)
    out = np.matmul(patches, W[:,0,:].T) + b  # (N, T, OC)
    return np.transpose(out, (0, 2, 1))  # (N, OC, T)

def conv1d_backward(grad_out, x, W):
    # grad_out: (N, OC, T), x: (N, 1, T), W: (OC, 1, KS)
    N, _, T = x.shape
    OC = W.shape[0]
    x_pad = np.pad(x, ((0,0),(0,0),(PADDING,PADDING)), mode='constant')
    patches = np.lib.stride_tricks.sliding_window_view(x_pad[:,0,:], KERNEL_SIZE, axis=1)  # (N, T, KS)
    # grad_W: (OC, KS) = sum_{N,T} grad_out[N,:,T][:,None] * patches[N,T,:][None,:]
    # grad_out is (N, OC, T) -> transpose to (N, T, OC)
    g = np.transpose(grad_out, (0, 2, 1))  # (N, T, OC)
    grad_W = np.einsum('ntk,nto->ok', patches, g)  # (KS, OC) -> transpose to (OC, KS)
    grad_b = g.sum(axis=(0,1))  # (OC,)
    # grad_input: (N, 1, T) - not needed because we stop at normalization
    return grad_W.T, grad_b  # grad_W shape (OC, KS)

def softmax_crossentropy_grad(logits, y):
    # logits: (N, C), y: (N,)
    N = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(N), y] -= 1.0
    return probs / N

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Per-position normalization
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = ((Xf - mean) / std).astype(np.float32)  # (N, d)
    Xn = Xn[:, None, :]  # (N, 1, d)

    # Initialize parameters
    # Conv: (OC, 1, KS)
    W_conv = (rng.uniform(-1, 1, (OUT_CHANNELS, 1, KERNEL_SIZE)) * math.sqrt(6.0 / (1 * KERNEL_SIZE))).astype(np.float32)
    b_conv = np.zeros(OUT_CHANNELS, np.float32)
    # FC: (C, OC)
    W_fc = (rng.uniform(-1, 1, (C, OUT_CHANNELS)) * math.sqrt(6.0 / OUT_CHANNELS)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B, 1, T)
            yy = y[idx]          # (B,)

            # Forward
            h_conv = conv1d_forward(x, W_conv, b_conv)          # (B, OC, T)
            h_relu = np.maximum(h_conv, 0)                      # (B, OC, T)
            h_pool = h_relu.mean(axis=2)                        # (B, OC)
            logits = h_pool @ W_fc.T + b_fc                     # (B, C)

            # Loss gradient
            g_logits = softmax_crossentropy_grad(logits, yy)    # (B, C)

            # Backward FC
            grad_W_fc = g_logits.T @ h_pool + L2 * W_fc         # (C, OC)
            grad_b_fc = g_logits.sum(axis=0)                    # (C,)

            # Backward pool
            g_pool = g_logits @ W_fc                            # (B, OC)
            g_relu = g_pool[:, :, None] / h_conv.shape[2]       # (B, OC, 1) broadcast to (B, OC, T)

            # Backward ReLU
            g_conv = g_relu * (h_conv > 0)                      # (B, OC, T)

            # Backward Conv
            grad_W_conv, grad_b_conv = conv1d_backward(g_conv, x, W_conv)
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # magic, d, C, OC, KS
    header = struct.pack("<5i", 0x434E4E31, d, C, OUT_CHANNELS, KERNEL_SIZE)
    # mean[d], std[d] as float32
    body = mean.astype("<f4").tobytes() + std.astype("<f4").tobytes()
    # conv_W[OC*KS], conv_b[OC], fc_W[C*OC], fc_b[C]
    body += W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes()
    body += W_fc.astype("<f4").tobytes() + b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class index. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], OC = hd[3], KS = hd[4];
    if (d != 64 || C != 2 || OC != 8 || KS != 3) { fprintf(stderr, "unexpected architecture dims\n"); return 3; }

    // Expected weight size: header 20 bytes + mean[64]*4 + std[64]*4 + conv_W[8*3]*4 + conv_b[8]*4 + fc_W[2*8]*4 + fc_b[2]*4
    long expected = 20 + (long)d * 4 * 2 + (long)OC * KS * 4 + (long)OC * 4 + (long)C * OC * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5); // after 5 int32
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *conv_W = ptr; ptr += OC * KS;
    const float *conv_b = ptr; ptr += OC;
    const float *fc_W = ptr; ptr += C * OC;
    const float *fc_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Temporary buffers
    float xn[64];          // normalized input
    float conv_out[8][64]; // after conv
    float pool_out[8];     // after global avg pool
    float logits[2];       // final scores

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1d: 1 input channel, OC output channels, kernel KS=3, padding=1
        for (int oc = 0; oc < OC; oc++) {
            const float *w = conv_W + oc * KS;
            float b = conv_b[oc];
            for (int t = 0; t < d; t++) {
                float sum = b;
                // kernel indices: t-1, t, t+1 (with zero padding)
                if (t > 0)     sum += xn[t - 1] * w[0];
                sum += xn[t] * w[1];
                if (t + 1 < d) sum += xn[t + 1] * w[2];
                conv_out[oc][t] = sum;
            }
        }

        // ReLU + Global Average Pool
        for (int oc = 0; oc < OC; oc++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[oc][t];
                sum += (v > 0.0f) ? v : 0.0f;
            }
            pool_out[oc] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int oc = 0; oc < OC; oc++) {
                sum += pool_out[oc] * fc_W[c * OC + oc];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```