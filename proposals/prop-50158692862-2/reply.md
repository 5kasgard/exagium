```hypothesis
Family: label-cnn1d (1D convolutional network for fixed-length byte sequences).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that 1D convolutions capture with translation invariance. A two-layer CNN with global pooling has few parameters, trains quickly, and should outperform the linear baseline on this task.
Failure: If dev accuracy does not exceed label-linear, or if inference cost per item is significantly higher.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences (64 samples).
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1d(1->16, k=3, pad=1, ReLU)
              -> Conv1d(16->32, k=3, pad=1, ReLU) -> GlobalAvgPool -> Linear(32->2)
Training: Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)), seed=1.
Exported weights: magic 0x434E4E31, d, C1, C2, K, mean[d], std[d],
  conv1_w[C1][K], conv1_b[C1], conv2_w[C2][C1*K], conv2_b[C2], fc_w[32][2], fc_b[2] (all float32)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100
C1, C2, K = 16, 32, 3  # channels and kernel size


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, kernel, pad):  # x: (N, C, L) -> (N*L, C*kernel)
    N, C, L = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad)), mode='constant')
    strides = xp.strides
    shape = (N, C, L, kernel)
    strd = (strides[0], strides[1], strides[2], strides[2])
    cols = np.lib.stride_tricks.as_strided(xp, shape=shape, strides=strd, writeable=False)
    return cols.reshape(N * L, C * kernel)


def col2im(cols, x_shape, kernel, pad):  # cols: (N*L, C*kernel) -> (N, C, L)
    N, C, L = x_shape
    xp = np.zeros((N, C, L + 2 * pad), dtype=cols.dtype)
    cols_reshaped = cols.reshape(N, L, C, kernel).transpose(0, 2, 1, 3)
    for k in range(kernel):
        xp[:, :, k:k + L] += cols_reshaped[:, :, :, k]
    return xp[:, :, pad:-pad] if pad else xp


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X_bytes.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # per-position z-score
    X = X_bytes.astype(np.float64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std
    X = X[:, None, :]  # (N, 1, d)

    # init weights
    # conv1: (C1, 1*K)
    W1 = (rng.uniform(-1, 1, (C1, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b1 = np.zeros(C1, np.float32)
    # conv2: (C2, C1*K)
    W2 = (rng.uniform(-1, 1, (C2, C1 * K)) * math.sqrt(6.0 / (C1 * K))).astype(np.float32)
    b2 = np.zeros(C2, np.float32)
    # fc: (32, 2) because after global avg pool we have C2=32
    W3 = (rng.uniform(-1, 1, (C2, C)) * math.sqrt(6.0 / C2)).astype(np.float32)
    b3 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2, W3, b3]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx].astype(np.float32)  # (B, 1, d)
            yy = y[idx]
            B = x.shape[0]

            # forward
            # conv1
            col1 = im2col(x, K, 1)  # (B*d, K)
            z1 = col1 @ W1.T + b1  # (B*d, C1)
            a1 = np.maximum(z1, 0)
            # conv2
            a1_3d = a1.reshape(B, d, C1).transpose(0, 2, 1)  # (B, C1, d)
            col2 = im2col(a1_3d, K, 1)  # (B*d, C1*K)
            z2 = col2 @ W2.T + b2  # (B*d, C2)
            a2 = np.maximum(z2, 0)
            # global avg pool
            a2_3d = a2.reshape(B, d, C2).transpose(0, 2, 1)  # (B, C2, d)
            pool = a2_3d.mean(axis=2)  # (B, C2)
            # linear
            logits = pool @ W3 + b3  # (B, C)
            # softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B  # (B, C)

            # backward
            # fc
            grad_W3 = pool.T @ grad_logits  # (C2, C)
            grad_b3 = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W3.T  # (B, C2)

            # global avg pool backward
            grad_a2_3d = grad_pool[:, :, None] / d  # (B, C2, 1) broadcast to (B, C2, d)
            grad_a2 = grad_a2_3d.transpose(0, 2, 1).reshape(B * d, C2)  # (B*d, C2)

            # ReLU2
            grad_z2 = grad_a2 * (z2 > 0)
            # conv2
            grad_W2 = grad_z2.T @ col2  # (C2, C1*K)
            grad_b2 = grad_z2.sum(axis=0)
            grad_col2 = grad_z2 @ W2  # (B*d, C1*K)

            # col2im for conv2 input (a1_3d)
            grad_a1_3d = col2im(grad_col2, (B, C1, d), K, 1)  # (B, C1, d)
            grad_a1 = grad_a1_3d.transpose(0, 2, 1).reshape(B * d, C1)  # (B*d, C1)

            # ReLU1
            grad_z1 = grad_a1 * (z1 > 0)
            # conv1
            grad_W1 = grad_z1.T @ col1  # (C1, K)
            grad_b1 = grad_z1.sum(axis=0)
            # grad_col1 not needed further

            # add L2
            grad_W1 += L2 * W1
            grad_W2 += L2 * W2
            grad_W3 += L2 * W3

            grads = [grad_W1, grad_b1, grad_W2, grad_b2, grad_W3, grad_b3]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, C1, C2, K)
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
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic 0x434E4E31, d, C1, C2, K, mean[d], std[d],
 *   conv1_w[C1][K], conv1_b[C1], conv2_w[C2][C1*K], conv2_b[C2], fc_w[C2][2], fc_b[2] (all float32). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C1 = hd[2], C2 = hd[3], K = hd[4];
    if (d != 64 || K != 3) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W1 = std + d;
    const float *b1 = W1 + C1 * K;
    const float *W2 = b1 + C1;
    const float *b2 = W2 + C2 * C1 * K;
    const float *W3 = b2 + C2;
    const float *b3 = W3 + C2 * 2;
    long expected = 20 + (long)d * 2 + (long)C1 * K + C1 + (long)C2 * C1 * K + C2 + (long)C2 * 2 + 2;
    expected *= 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_buf = malloc(d * sizeof(float));
    float *conv1_out = malloc((long)d * C1 * sizeof(float));
    float *conv2_out = malloc((long)d * C2 * sizeof(float));
    float *pool = malloc(C2 * sizeof(float));
    float *logits = malloc(2 * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) in_buf[j] = (xi[j] - mean[j]) / std[j];

        // conv1: (1, d) -> (C1, d), kernel 3, pad 1
        for (int c = 0; c < C1; c++) {
            for (int t = 0; t < d; t++) {
                float sum = b1[c];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1;
                    if (idx >= 0 && idx < d) sum += in_buf[idx] * W1[c * K + kk];
                }
                conv1_out[c * d + t] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // conv2: (C1, d) -> (C2, d), kernel 3, pad 1
        for (int c = 0; c < C2; c++) {
            for (int t = 0; t < d; t++) {
                float sum = b2[c];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1;
                    if (idx >= 0 && idx < d) {
                        for (int c1 = 0; c1 < C1; c1++) {
                            sum += conv1_out[c1 * d + idx] * W2[(c * C1 + c1) * K + kk];
                        }
                    }
                }
                conv2_out[c * d + t] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global average pool
        for (int c = 0; c < C2; c++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv2_out[c * d + t];
            pool[c] = sum / d;
        }

        // linear
        logits[0] = b3[0];
        logits[1] = b3[1];
        for (int c = 0; c < C2; c++) {
            logits[0] += pool[c] * W3[c * 2];
            logits[1] += pool[c] * W3[c * 2 + 1];
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```