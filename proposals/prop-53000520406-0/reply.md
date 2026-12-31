```hypothesis
Family: label-conv1d (1D convolutional detector). Normal sinusoids have smooth local structure; anomalies (spikes, level shifts, frequency changes) create distinctive short-time signatures. A tiny CNN with 8 filters of width 5, ReLU, global max-pooling, and a linear head learns these signatures. It adds only ~1k parameters and ~5k FLOPs/item, so it should beat the per-position linear baseline on accuracy while staying very fast.
```python
"""label-conv1d: tiny 1D CNN for fixed-size ordinal byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-scoring -> Conv1d(1->8, kernel=5, stride=1, valid) -> ReLU ->
GlobalMaxPool -> Linear(8->2). Trained with Adam (lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))).
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights layout (little-endian):
  magic=0x434E5631 (int32), d=64 (int32), F=8 (int32), K=5 (int32), C=2 (int32)
  mean[d] (float32), std[d] (float32)
  W_conv[F][K] (float32), b_conv[F] (float32)
  W_lin[C][F] (float32), b_lin[C] (float32)
Total size = 20 + 4*(d*2 + F*K + F + C*F + C) bytes.
"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F, K = 8, 5  # filters, kernel size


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
    C = card["classes"]
    n, d = X.shape
    assert d == 64

    rng = np.random.default_rng(SEED)

    # per-position z-scoring
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)  # (n, d)

    # Initialize weights
    # Conv: (F, K)
    W_conv = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    # Linear: (C, F)
    W_lin = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (b, d)
            yy = y[idx]          # (b,)
            b = x.shape[0]

            # Forward: conv valid -> (b, F, d-K+1)
            conv_out = np.zeros((b, F, d - K + 1), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, f, :] += x[:, k:k + d - K + 1] * W_conv[f, k]
            conv_out += b_conv.reshape(1, F, 1)
            relu_out = np.maximum(conv_out, 0)
            # Global max pool over time -> (b, F)
            pooled = relu_out.max(axis=2)
            # Linear
            logits = pooled @ W_lin.T + b_lin  # (b, C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b  # (b, C)

            # Backprop linear
            grad_W_lin = grad_logits.T @ pooled + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W_lin  # (b, F)

            # Backprop max pool: route gradient to max positions
            grad_relu = np.zeros_like(relu_out)
            max_idx = relu_out.argmax(axis=2)  # (b, F)
            for i in range(b):
                for f in range(F):
                    grad_relu[i, f, max_idx[i, f]] = grad_pooled[i, f]

            # Backprop ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backprop conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = grad_conv.sum(axis=(0, 2))
            for f in range(F):
                for k in range(K):
                    grad_W_conv[f, k] = (grad_conv[:, f, :] * x[:, k:k + d - K + 1]).sum() + L2 * W_conv[f, k]

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x434E5631  # 'CNV1'
    out = struct.pack("<5i", magic, d, F, K, C)
    out += mu.tobytes() + sd.tobytes()
    out += W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes() + b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * F * (d - K + 1));
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // Conv1d valid
        int T = d - K + 1;
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + (long)f * K;
            float bf = b_conv[f];
            for (int t = 0; t < T; t++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) {
                    sum += xn[t + kk] * wf[kk];
                }
                conv_out[(long)f * T + t] = sum > 0 ? sum : 0;  // ReLU
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[(long)f * T];
            for (int t = 1; t < T; t++) {
                float v = conv_out[(long)f * T + t];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            const float *wc = W_lin + (long)c * F;
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * wc[f];
            }
            logits[c] = sum;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```