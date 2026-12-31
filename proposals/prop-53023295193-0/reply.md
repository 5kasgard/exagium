```hypothesis
Family: label-conv1d (small 1D CNN with global average pooling).  
Why: The anomalies are local (spike), step (level shift), or periodic (frequency change) patterns in a 64-sample sequence. A 1D convolution with a few filters can detect these motifs, and global pooling yields translation-invariant features for a tiny linear head. This should surpass the per-byte linear baseline (which ignores temporal context) at very low inference cost (≈2k multiply-adds per item).  
Failure sign: Dev accuracy ≤ label-linear (≈0.9695) or instructions per item exceed 10k.
```

```python
"""label-conv1d: 1D CNN with global average pooling for anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: input 64x1 -> dequantize -> Conv1d(8 filters, kernel=5, pad=2, ReLU) -> GAP -> Linear(2) -> logits.
Exported weights: magic 0x434E4E31, int32 header, then float32 arrays in order:
conv_w [8,1,5], conv_b [8], fc_w [2,8], fc_b [2]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
# Model hyperparameters
IN_LEN, IN_CH, OUT_CH, KERNEL, NUM_CLASSES = 64, 1, 8, 5, 2
PAD = KERNEL // 2  # 2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dequantize(bytes_arr):
    # (x+4)/8*255 -> x = byte/255*8 - 4
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0


def conv1d_forward(x, w, b):
    # x: (N, L, 1), w: (C_out, 1, K), b: (C_out,)
    N, L, _ = x.shape
    K = w.shape[2]
    out_L = L  # padding=2, stride=1
    out = np.zeros((N, out_L, w.shape[0]), dtype=np.float32)
    # im2col
    x_pad = np.pad(x, ((0,0),(PAD,PAD),(0,0)), mode='constant')
    for i in range(out_L):
        patch = x_pad[:, i:i+K, :]  # (N, K, 1)
        out[:, i, :] = (patch @ w.transpose(0,2,1).squeeze(1).T) + b  # (N, C_out)
    return out


def conv1d_backward(grad_out, x, w):
    # grad_out: (N, L, C_out), x: (N, L, 1), w: (C_out, 1, K)
    N, L, _ = x.shape
    K = w.shape[2]
    x_pad = np.pad(x, ((0,0),(PAD,PAD),(0,0)), mode='constant')
    grad_w = np.zeros_like(w)
    grad_b = grad_out.sum(axis=(0,1))
    grad_x_pad = np.zeros_like(x_pad)
    for i in range(L):
        patch = x_pad[:, i:i+K, :]  # (N, K, 1)
        # grad_w: (C_out, 1, K) += sum_N (grad_out[:,i,:].T @ patch[:,:,0]) -> (C_out, K)
        grad_w += (grad_out[:, i, :].T @ patch[:, :, 0])[:, :, None]  # (C_out, K, 1)
        # grad_x_pad: (N, K, 1) += grad_out[:,i,:] @ w[:,0,:] -> (N, K)
        grad_x_pad[:, i:i+K, 0] += grad_out[:, i, :] @ w[:, 0, :]
    grad_x = grad_x_pad[:, PAD:PAD+L, :]
    return grad_x, grad_w, grad_b


def linear_forward(x, w, b):
    return x @ w.T + b


def linear_backward(grad_out, x, w):
    grad_w = grad_out.T @ x
    grad_b = grad_out.sum(axis=0)
    grad_x = grad_out @ w
    return grad_x, grad_w, grad_b


def softmax_cross_entropy_grad(logits, y):
    # logits: (N, C), y: (N,)
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(len(y)), y] -= 1.0
    return probs / len(y)


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == IN_LEN
    assert card["classes"] == NUM_CLASSES

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, IN_LEN)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Dequantize once
    X = dequantize(X_bytes)  # (n, 64)
    X = X[:, :, None]  # (n, 64, 1)

    rng = np.random.default_rng(SEED)
    # He initialization for ReLU
    w_conv = rng.normal(0, math.sqrt(2.0 / (IN_CH * KERNEL)), (OUT_CH, IN_CH, KERNEL)).astype(np.float32)
    b_conv = np.zeros(OUT_CH, np.float32)
    w_fc = rng.normal(0, math.sqrt(2.0 / OUT_CH), (NUM_CLASSES, OUT_CH)).astype(np.float32)
    b_fc = np.zeros(NUM_CLASSES, np.float32)

    params = [w_conv, b_conv, w_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]
            y_batch = y[idx]

            # Forward
            conv_out = conv1d_forward(x_batch, w_conv, b_conv)
            relu_out = np.maximum(conv_out, 0)
            gap_out = relu_out.mean(axis=1)  # (B, OUT_CH)
            logits = linear_forward(gap_out, w_fc, b_fc)

            # Loss gradient
            grad_logits = softmax_cross_entropy_grad(logits, y_batch)

            # Backward
            grad_gap, grad_w_fc, grad_b_fc = linear_backward(grad_logits, gap_out, w_fc)
            grad_relu = grad_gap[:, None, :] / IN_LEN  # (B, 1, OUT_CH) broadcast to (B, L, OUT_CH)
            grad_relu[relu_out == 0] = 0  # ReLU mask
            grad_conv, grad_w_conv, grad_b_conv = conv1d_backward(grad_relu, x_batch, w_conv)

            # L2 regularization
            grad_w_conv += L2 * w_conv
            grad_w_fc += L2 * w_fc

            grads = [grad_w_conv, grad_b_conv, grad_w_fc, grad_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, IN_LEN, IN_CH, OUT_CH, KERNEL, NUM_CLASSES)
    # Note: header has 6 ints? Actually we need magic, IN_LEN, IN_CH, OUT_CH, KERNEL, NUM_CLASSES -> 6 ints.
    # Let's fix: we'll pack 6 ints.
    header = struct.pack("<6i", magic, IN_LEN, IN_CH, OUT_CH, KERNEL, NUM_CLASSES)
    body = (
        w_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        w_fc.astype("<f4").tobytes() +
        b_fc.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (nw < 24) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights: magic mismatch\n"); return 3; }
    int IN_LEN = hd[1], IN_CH = hd[2], OUT_CH = hd[3], KERNEL = hd[4], NUM_CLASSES = hd[5];
    if (IN_LEN != 64 || IN_CH != 1 || OUT_CH != 8 || KERNEL != 5 || NUM_CLASSES != 2) {
        fprintf(stderr, "bad weights: unexpected dimensions\n"); return 3;
    }
    int PAD = KERNEL / 2;  // 2
    int OUT_LEN = IN_LEN;  // padding=2, stride=1

    long expected = 24 + 4L * (OUT_CH * IN_CH * KERNEL + OUT_CH + NUM_CLASSES * OUT_CH + NUM_CLASSES);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    float *p = (float *)(wb + 24);
    float *conv_w = p; p += OUT_CH * IN_CH * KERNEL;
    float *conv_b = p; p += OUT_CH;
    float *fc_w = p; p += NUM_CLASSES * OUT_CH;
    float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = (float *)malloc(OUT_LEN * OUT_CH * sizeof(float));
    float *gap = (float *)malloc(OUT_CH * sizeof(float));
    float *logits = (float *)malloc(NUM_CLASSES * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != IN_LEN) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, IN_LEN); return 3; }

        // Dequantize: (byte/255)*8 - 4
        float input[IN_LEN];
        for (int j = 0; j < IN_LEN; j++) input[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        // Conv1D + ReLU
        for (int oc = 0; oc < OUT_CH; oc++) {
            conv_b[oc] = conv_b[oc]; // just to silence unused warning if any
            for (int t = 0; t < OUT_LEN; t++) {
                float sum = conv_b[oc];
                for (int kw = 0; kw < KERNEL; kw++) {
                    int idx = t + kw - PAD;
                    float val = (idx >= 0 && idx < IN_LEN) ? input[idx] : 0.0f;
                    sum += val * conv_w[oc * KERNEL + kw];
                }
                conv_out[t * OUT_CH + oc] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pooling
        for (int oc = 0; oc < OUT_CH; oc++) {
            float sum = 0.0f;
            for (int t = 0; t < OUT_LEN; t++) sum += conv_out[t * OUT_CH + oc];
            gap[oc] = sum / OUT_LEN;
        }

        // Linear layer
        for (int c = 0; c < NUM_CLASSES; c++) {
            float sum = fc_b[c];
            for (int oc = 0; oc < OUT_CH; oc++) sum += gap[oc] * fc_w[c * OUT_CH + oc];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < NUM_CLASSES; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(conv_out); free(gap); free(logits);
    if (x) free(x); free(wb);
    return 0;
}
```