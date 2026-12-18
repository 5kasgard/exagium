```hypothesis
Family: label-cnn1d (1D CNN with global average pooling).  
Why: Anomalies are local temporal patterns (spikes, frequency shifts) in a 64‑step sinusoid. A small 1D convolution (kernel=5, 16 filters) captures these motifs with shared weights, followed by global average pooling and a linear head. This adds non‑linearity and translation invariance over the linear baseline while keeping inference cost low (~5k FLOPs/item).  
Failure signal: If dev accuracy does not exceed label‑linear by ≥1 % the extra complexity is not justified.
```

```python
"""1D CNN for anomaly detection on 64‑byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: input (64) -> standardize -> Conv1D(kernel=5, filters=16, same padding) -> ReLU
-> GlobalAvgPool -> Dense(2) -> softmax. Trained with Adam (lr=1e-3, 50 epochs, batch=64).
Weights exported as: magic(0x434E4E31), d, K, F, C; mean[d], inv_std[d]; conv_w[F][K], conv_b[F];
dense_w[F][C], dense_b[C] (all float32 little-endian)."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
SEED = 1
KERNEL = 5
FILTERS = 16
CLASSES = 2
LR = 1e-3
EPOCHS = 50
BATCH = 64
L2 = 1e-5
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPS = 1e-8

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
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Normalization on full training set (tuning split not used for final model)
    rng = np.random.default_rng(SEED)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    inv_std = 1.0 / std
    X_norm = (X.astype(np.float32) - mean) * inv_std  # (n, d)

    # Parameters
    # Conv: (F, K)
    conv_w = rng.normal(0, math.sqrt(2.0 / KERNEL), (FILTERS, KERNEL)).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    # Dense: (F, C)
    dense_w = rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, CLASSES)).astype(np.float32)
    dense_b = np.zeros(CLASSES, np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    half_k = KERNEL // 2
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]           # (b, d)
            yb = y[idx]               # (b,)

            # ----- Forward -----
            # Conv + ReLU
            b = x.shape[0]
            conv_out = np.zeros((b, d, FILTERS), np.float32)
            for f in range(FILTERS):
                for t_step in range(d):
                    val = conv_b[f]
                    for k in range(KERNEL):
                        idx_in = t_step - half_k + k
                        if 0 <= idx_in < d:
                            val += x[:, idx_in] * conv_w[f, k]
                    conv_out[:, t_step, f] = val
            np.maximum(conv_out, 0, out=conv_out)  # ReLU in-place
            # Global average pooling
            avg = conv_out.mean(axis=1)            # (b, F)
            # Dense
            logits = avg @ dense_w + dense_b       # (b, C)

            # Softmax + cross-entropy gradient
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(b), yb] -= 1.0
            dlogits = probs / b                    # (b, C)

            # ----- Backward -----
            # Dense
            grad_dense_w = avg.T @ dlogits         # (F, C)
            grad_dense_b = dlogits.sum(axis=0)     # (C,)
            davg = dlogits @ dense_w.T             # (b, F)

            # GlobalAvgPool gradient
            dconv_out = davg[:, np.newaxis, :] / d # (b, d, F)

            # ReLU gradient
            dconv_out[conv_out == 0] = 0

            # Conv gradient
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(FILTERS):
                for t_step in range(d):
                    g = dconv_out[:, t_step, f]    # (b,)
                    grad_conv_b[f] += g.sum()
                    for k in range(KERNEL):
                        idx_in = t_step - half_k + k
                        if 0 <= idx_in < d:
                            grad_conv_w[f, k] += np.dot(g, x[:, idx_in])

            # L2 regularization
            grad_conv_w += L2 * conv_w
            grad_dense_w += L2 * dense_w

            grads = [grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = ADAM_BETA1 * m[i] + (1 - ADAM_BETA1) * g
                v[i] = ADAM_BETA2 * v[i] + (1 - ADAM_BETA2) * (g * g)
                m_hat = m[i] / (1 - ADAM_BETA1 ** t)
                v_hat = v[i] / (1 - ADAM_BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + ADAM_EPS)

    # Export weights
    magic = 0x434E4E31  # "CNN1"
    header = struct.pack("<5I", magic, d, KERNEL, FILTERS, CLASSES)
    body = bytearray()
    body += mean.astype("<f4").tobytes()
    body += inv_std.astype("<f4").tobytes()
    body += conv_w.astype("<f4").tobytes()
    body += conv_b.astype("<f4").tobytes()
    body += dense_w.astype("<f4").tobytes()
    body += dense_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* 1D CNN inference for label-cnn1d: ./infer weights.bin in.rec N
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
    uint32_t *hd = (uint32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 5 || F != 16 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    // Expected file size: header(20) + mean[64]*4 + inv_std[64]*4 + conv_w[16*5]*4 + conv_b[16]*4 + dense_w[16*2]*4 + dense_b[2]*4
    long expected = 20 + 4L * (64 + 64 + 16*5 + 16 + 16*2 + 2);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(wb + 20);
    float *mean = ptr; ptr += 64;
    float *inv_std = ptr; ptr += 64;
    float *conv_w = ptr; ptr += 16 * 5;
    float *conv_b = ptr; ptr += 16;
    float *dense_w = ptr; ptr += 16 * 2;
    float *dense_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_norm[64];
    float avg[16];
    float scores[2];
    int half_k = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            in_norm[j] = (xi[j] - mean[j]) * inv_std[j];
        }

        // Conv + ReLU + GlobalAvgPool
        for (int f = 0; f < F; f++) {
            float sum_avg = 0.0f;
            for (int t = 0; t < d; t++) {
                float val = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - half_k + kk;
                    if (idx >= 0 && idx < d) {
                        val += in_norm[idx] * conv_w[f * K + kk];
                    }
                }
                if (val > 0.0f) sum_avg += val;
            }
            avg[f] = sum_avg / d;
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float score = dense_b[c];
            for (int f = 0; f < F; f++) {
                score += avg[f] * dense_w[f * C + c];
            }
            scores[c] = score;
        }

        // Argmax
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```