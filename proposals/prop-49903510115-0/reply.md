```hypothesis
Family: label-conv1d. A tiny 1D CNN (8 filters, kernel 5, global max-pool, linear head) on per-position z-scored bytes. Local anomalies (spikes, level shifts, frequency changes) produce strong localized filter responses that max-pooling preserves, whereas a linear model must spread weight across all positions. If dev accuracy does not exceed label-linear, the hypothesis fails.
```
```python
"""label-conv1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1D(8 filters, kernel=5, pad=same) -> ReLU -> GlobalMaxPool -> Linear(2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic (seed=1)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
NUM_FILTERS, KERNEL_SIZE = 8, 5
PAD = KERNEL_SIZE // 2  # same padding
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
    d = card["input"]["bytes"]
    assert d == 64 and card["classes"] == 2
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Per-position z-score on training data
    mu = X_bytes.mean(axis=0).astype(np.float32)
    sd = X_bytes.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X = ((X_bytes.astype(np.float32) - mu) / sd)  # (n, d)

    rng = np.random.default_rng(SEED)
    C = 2
    # Conv weights: (num_filters, kernel_size)
    W_conv = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE)) * math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    # FC weights: (num_filters, C)
    W_fc = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * math.sqrt(6.0 / NUM_FILTERS)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(Xb):
        # Xb: (B, d) -> (B, d, 1) for conv
        B = Xb.shape[0]
        # Pad
        Xp = np.pad(Xb, ((0, 0), (PAD, PAD)), mode='constant')  # (B, d+2*pad)
        # Conv: (B, d, num_filters)
        conv_out = np.zeros((B, d, NUM_FILTERS), np.float32)
        for f in range(NUM_FILTERS):
            for k in range(KERNEL_SIZE):
                conv_out[:, :, f] += Xp[:, k:k+d] * W_conv[f, k]
            conv_out[:, :, f] += b_conv[f]
        # ReLU
        h = np.maximum(conv_out, 0)
        # Global max pool over time -> (B, num_filters)
        pooled = h.max(axis=1)
        # FC
        logits = pooled @ W_fc + b_fc
        return logits, pooled, h

    def backward(Xb, pooled, h, grad_logits):
        B = Xb.shape[0]
        # FC grads
        grad_W_fc = pooled.T @ grad_logits + L2 * W_fc
        grad_b_fc = grad_logits.sum(axis=0)
        # Pooling grad: (B, num_filters) -> (B, d, num_filters)
        grad_pool = grad_logits @ W_fc.T  # (B, num_filters)
        grad_h = np.zeros_like(h)
        # Max pool backprop: route gradient to max positions
        for f in range(NUM_FILTERS):
            max_idx = h[:, :, f].argmax(axis=1)  # (B,)
            grad_h[np.arange(B), max_idx, f] = grad_pool[:, f]
        # ReLU grad
        grad_h[h <= 0] = 0
        # Conv grads
        Xp = np.pad(Xb, ((0, 0), (PAD, PAD)), mode='constant')
        grad_W_conv = np.zeros_like(W_conv)
        grad_b_conv = np.zeros_like(b_conv)
        for f in range(NUM_FILTERS):
            grad_b_conv[f] = grad_h[:, :, f].sum()
            for k in range(KERNEL_SIZE):
                grad_W_conv[f, k] = (Xp[:, k:k+d] * grad_h[:, :, f]).sum()
        grad_W_conv += L2 * W_conv
        return [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            logits, pooled, h = forward(Xb)
            # Softmax + CE grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad_logits = probs / len(yb)
            grads = backward(Xb, pooled, h, grad_logits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights
    # Format: magic, d, num_filters, kernel_size, C
    # Then: mu[d], sd[d]
    # Then: W_conv[num_filters, kernel_size], b_conv[num_filters]
    # Then: W_fc[num_filters, C], b_fc[C]
    header = struct.pack("<5i", MAGIC, d, NUM_FILTERS, KERNEL_SIZE, C)
    body = (mu.tobytes() + sd.tobytes() +
            W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() + b_fc.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * 1D CNN: per-position z-score -> Conv1D(8, kernel=5, pad=same) -> ReLU -> GlobalMaxPool -> Linear(2) */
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
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    int PAD = K / 2;
    size_t expected = 20 + (size_t)d * 2 * 4 + (size_t)F * K * 4 + (size_t)F * 4 + (size_t)F * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *W_conv = sd + d;
    const float *b_conv = W_conv + (size_t)F * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xpad = malloc((d + 2 * PAD) * sizeof(float));
    float *conv_out = malloc((size_t)d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Z-score and pad
        for (int j = 0; j < d; j++) {
            float val = (xi[j] - mu[j]) / sd[j];
            xpad[PAD + j] = val;
        }
        for (int j = 0; j < PAD; j++) {
            xpad[j] = 0.0f;
            xpad[PAD + d + j] = 0.0f;
        }

        // Conv1D + ReLU
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < d; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += xpad[t + kk] * W_conv[f * K + kk];
                }
                float relu = sum > 0.0f ? sum : 0.0f;
                conv_out[t * F + f] = relu;
                if (relu > maxv) maxv = relu;
            }
            pooled[f] = maxv;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * W_fc[f * C + c];
            }
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(xpad); free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```