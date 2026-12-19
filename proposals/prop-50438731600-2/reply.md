```hypothesis
Family: label-cnn1d (1D CNN with global average pooling). Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a linear per-byte model cannot capture. A small 1D convolution (16 filters, kernel 3) followed by global average pooling and a linear layer should detect these patterns. If dev accuracy does not exceed label-linear, it suggests anomalies are not locally structured or the model overfits the small training set.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-scoring -> Conv1D(16 filters, kernel=3, padding=same) -> ReLU
-> GlobalAvgPool -> Linear(2). Trained with Adam (lr=1e-3, L2=1e-4), batch=64, epochs=100.
Weights format: magic 0x434E4E31, d, F, K, C; float32 mean[d], std[d], conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
F = 16          # number of filters
K = 3           # kernel size
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100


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
    d = X_bytes.shape[1]
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Per-position normalization
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X = (X - mean) / std  # (n, d)

    # Initialize weights
    # Conv: He initialization for ReLU
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32))
    conv_b = np.zeros(F, dtype=np.float32)
    # FC: Xavier initialization
    fc_w = (rng.normal(0, math.sqrt(2.0 / (F + C)), size=(F, C)).astype(np.float32))
    fc_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0

    def forward(x_batch):
        # x_batch: (b, d)
        b = x_batch.shape[0]
        # Conv1D with padding same (zero padding)
        # We'll implement by looping over positions (d=64, K=3, F=16 small)
        conv_out = np.zeros((b, d, F), dtype=np.float32)
        for f in range(F):
            for k in range(K):
                idx = np.arange(d) + k - 1  # padding same: index -1 and d are zero
                valid = (idx >= 0) & (idx < d)
                # vectorized: only add where valid
                conv_out[valid, np.where(valid)[0], f] += x_batch[np.where(valid)[0], idx[valid]] * conv_w[f, k]
        conv_out += conv_b
        np.maximum(conv_out, 0, out=conv_out)  # ReLU
        # Global average pooling
        pool = conv_out.mean(axis=1)  # (b, F)
        # Linear
        logits = pool @ fc_w + fc_b  # (b, C)
        return logits, pool, conv_out

    def backward(x_batch, y_batch, logits, pool, conv_out):
        b = x_batch.shape[0]
        # Softmax cross-entropy gradient
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(b), y_batch] -= 1.0
        probs /= b  # (b, C)

        # FC gradients
        grad_fc_w = pool.T @ probs + L2 * fc_w  # (F, C)
        grad_fc_b = probs.sum(axis=0)           # (C,)

        # Pool gradients
        grad_pool = probs @ fc_w.T  # (b, F)

        # Conv_out gradients (after ReLU)
        grad_conv_out = grad_pool[:, None, :] / d  # (b, 1, F) broadcast to (b, d, F)
        grad_conv_out[conv_out <= 0] = 0.0

        # Conv weight and bias gradients
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = grad_conv_out.sum(axis=(0, 1))  # (F,)
        for f in range(F):
            for k in range(K):
                idx = np.arange(d) + k - 1
                valid = (idx >= 0) & (idx < d)
                if valid.any():
                    grad_conv_w[f, k] = np.sum(x_batch[np.where(valid)[0], idx[valid]] * grad_conv_out[np.where(valid)[0], np.where(valid)[0], f])
        grad_conv_w += L2 * conv_w

        return [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            logits, pool, conv_out = forward(x_batch)
            grads = backward(x_batch, y_batch, logits, pool, conv_out)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, d, F, K, C
    header = struct.pack("<5i", 0x434E4E31, d, F, K, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        fc_w.astype("<f4").tobytes() +
        fc_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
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
    if (nw < 20) { fprintf(stderr, "weights too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + (long)d * 2 * 4 + (long)F * K * 4 + (long)F * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        float xnorm[64];
        for (int j = 0; j < d; j++) {
            float v = (float)xi[j];
            float s = std[j];
            xnorm[j] = (s != 0.0f) ? (v - mean[j]) / s : 0.0f;
        }

        // Conv1D (padding same, zero padding)
        for (int f = 0; f < F; f++) {
            for (int p = 0; p < d; p++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = p + kk - 1;
                    if (idx >= 0 && idx < d) {
                        sum += xnorm[idx] * conv_w[f * K + kk];
                    }
                }
                conv_out[p * F + f] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int p = 0; p < d; p++) sum += conv_out[p * F + f];
            pool[f] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```