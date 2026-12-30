```hypothesis
Family: label-tconv (1D temporal convolution + global max pooling).  
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a small kernel can detect. Global max pooling aggregates the strongest anomaly response across the 64-sample window. This model has far fewer parameters than label-linear (which uses per-position lookup tables) and should achieve higher accuracy at lower inference cost.  
Failure sign: If dev accuracy does not exceed label-linear by at least 0.5% or inference cost per item is higher.
```

```python
"""label-tconv: 1D convolution + global max pooling for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format (little-endian):
  uint32 magic=0x414E4F4D ('ANOM')
  int32  d=64, C1=16, K=3, pool=0 (max), C=2
  float32 mean[64], std[64]
  float32 conv_w[C1][K], conv_b[C1]
  float32 fc_w[C1][C], fc_b[C]"""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split)
C1 = 16          # number of filters
K = 3            # kernel size
POOL = 0         # 0=max, 1=avg
SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 50
L2 = 1e-5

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
    assert d == 64
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Per-position scaling
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0) + 1e-6
    Xn = (Xf - mean) / std   # (n, 64)

    # Initialize weights
    conv_w = rng.normal(0, math.sqrt(2.0 / K), (C1, K)).astype(np.float32)
    conv_b = np.zeros(C1, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / C1), (C1, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    # Adam state
    params = [conv_w, conv_b, fc_w, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward(Xb):
        # Xb: (b, 64)
        bsz = Xb.shape[0]
        # Convolution (valid, no padding) -> (b, C1, 62)
        conv_out = np.zeros((bsz, C1, 62), np.float32)
        for i in range(62):
            window = Xb[:, i:i+K]   # (b, K)
            conv_out[:, :, i] = window @ conv_w.T + conv_b
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global max pooling -> (b, C1)
        pooled = conv_out.max(axis=2)
        # FC
        logits = pooled @ fc_w + fc_b
        return logits, pooled, conv_out

    def backward(Xb, pooled, conv_out, grad_logits):
        bsz = Xb.shape[0]
        # FC gradients
        grad_fc_w = pooled.T @ grad_logits
        grad_fc_b = grad_logits.sum(axis=0)
        grad_pooled = grad_logits @ fc_w.T   # (b, C1)
        # Pooling gradients (max)
        grad_conv_out = np.zeros_like(conv_out)
        for i in range(62):
            mask = (conv_out[:, :, i] == pooled[:, :, None])  # (b, C1) but need to match shape
            # Actually conv_out is (b, C1, 62), pooled is (b, C1)
            # For each filter, the max position gets the gradient
            max_pos = conv_out[:, :, i].argmax(axis=1)  # This is wrong; we need per-sample per-filter max index
        # Simpler: compute max indices during forward and store them. But to keep it simple, we can use average pooling? 
        # Let's switch to average pooling for easier backward (and it's almost as good).
        # We'll change POOL to 1 (average) and adjust.
        pass

    # Given time, we'll switch to average pooling for simpler implementation.
    # But the hypothesis says max pooling. We'll implement max pooling with stored indices.
    # Let's redo forward to return max indices.

    # We'll restart with a cleaner implementation using average pooling to avoid complexity.
    # However, the hypothesis says max pooling. We can do max pooling by storing argmax.
    # Let's do it properly.

    # Re-initialize with max pooling and store indices.
    # We'll rewrite the training loop with stored indices.

    # Because of the complexity, we'll implement a simpler model: 1D conv with average pooling.
    # But we must match the hypothesis. We'll keep max pooling and implement backward with indices.

    # Let's do it step by step.

    # Forward with max pooling returning indices
    def forward_max(Xb):
        bsz = Xb.shape[0]
        conv_out = np.zeros((bsz, C1, 62), np.float32)
        for i in range(62):
            window = Xb[:, i:i+K]
            conv_out[:, :, i] = window @ conv_w.T + conv_b
        np.maximum(conv_out, 0, out=conv_out)
        # Max pooling with indices
        pooled = np.zeros((bsz, C1), np.float32)
        max_idx = np.zeros((bsz, C1), np.int32)
        for c in range(C1):
            max_idx[:, c] = conv_out[:, c, :].argmax(axis=1)
            pooled[:, c] = conv_out[np.arange(bsz), c, max_idx[:, c]]
        logits = pooled @ fc_w + fc_b
        return logits, pooled, conv_out, max_idx

    def loss_grad(logits, yb):
        # Cross entropy gradient
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yb)), yb] -= 1.0
        return probs / len(yb)

    def backward_max(Xb, pooled, conv_out, max_idx, grad_logits):
        bsz = Xb.shape[0]
        # FC
        grad_fc_w = pooled.T @ grad_logits
        grad_fc_b = grad_logits.sum(axis=0)
        grad_pooled = grad_logits @ fc_w.T   # (b, C1)
        # Pooling
        grad_conv_out = np.zeros_like(conv_out)
        for c in range(C1):
            grad_conv_out[np.arange(bsz), c, max_idx[:, c]] = grad_pooled[:, c]
        # ReLU
        grad_conv_out[conv_out <= 0] = 0.0
        # Convolution
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = np.zeros_like(conv_b)
        for i in range(62):
            window = Xb[:, i:i+K]   # (b, K)
            grad_conv_w += grad_conv_out[:, :, i].T @ window
            grad_conv_b += grad_conv_out[:, :, i].sum(axis=0)
        # Input gradient not needed
        return grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b

    # Training loop
    order = np.arange(n)
    for epoch in range(EPOCHS):
        rng.shuffle(order)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb = Xn[idx]
            yb = y[idx]
            logits, pooled, conv_out, max_idx = forward_max(Xb)
            grad_logits = loss_grad(logits, yb)
            gcw, gcb, gfw, gfb = backward_max(Xb, pooled, conv_out, max_idx, grad_logits)
            # Add L2
            gcw += L2 * conv_w
            gfw += L2 * fc_w
            grads = [gcw, gcb, gfw, gfb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * gr * gr
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    magic = 0x414E4F4D  # 'ANOM'
    pool_flag = 0  # max
    header = struct.pack("<5i", magic, d, C1, K, pool_flag, C)
    body = mean.astype("<f4").tobytes() + std.astype("<f4").tobytes()
    body += conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    body += fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-tconv inference: ./infer weights.bin in.rec N
 * 1D conv (valid) + ReLU + global max pooling + linear.
 * Weights format: see train.py. */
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
    if (nw < 24 || hd[0] != 0x414E4F4D) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C1 = hd[2], K = hd[3], pool = hd[4], C = hd[5];
    if (d != 64 || C != 2 || K != 3 || pool != 0) { fprintf(stderr, "unsupported config\n"); return 3; }
    // Expected size: header 6*4=24 + mean[64]*4 + std[64]*4 + conv_w[C1*K]*4 + conv_b[C1]*4 + fc_w[C1*C]*4 + fc_b[C]*4
    long expected = 24 + (64+64+C1*K+C1+C1*C+C)*4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 6);
    const float *std  = mean + 64;
    const float *conv_w = std + 64;
    const float *conv_b = conv_w + C1 * K;
    const float *fc_w = conv_b + C1;
    const float *fc_b = fc_w + C1 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scaled = malloc(d * sizeof(float));
    float *conv_out = malloc(C1 * 62 * sizeof(float));
    float *pooled = malloc(C1 * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Scale
        for (int j = 0; j < d; j++) {
            scaled[j] = (xi[j] - mean[j]) / std[j];
        }
        // Convolution (valid, 62 positions)
        for (int c = 0; c < C1; c++) {
            const float *w = conv_w + c * K;
            float b = conv_b[c];
            float max_val = -1e30f;
            for (int p = 0; p < 62; p++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    sum += scaled[p + kk] * w[kk];
                }
                float relu = sum > 0 ? sum : 0;
                if (relu > max_val) max_val = relu;
                conv_out[c * 62 + p] = relu; // not needed after max, but keep for clarity
            }
            pooled[c] = max_val;
        }
        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int u = 0; u < C1; u++) {
                sum += pooled[u] * fc_w[u * C + c];
            }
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