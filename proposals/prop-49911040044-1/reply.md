```hypothesis
Family: label-conv1d – a tiny 1D CNN with global max-pooling. The anomalies (spikes, level shifts, frequency changes) create local spectral/temporal patterns that convolutional filters can detect better than per-position linear weights. If dev accuracy does not exceed label-linear by ≥1 pp, the extra complexity is not justified.
```

```python
"""label-conv1d: 1D CNN with global max-pooling for anomaly detection.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy+stdlib only.
Architecture: per-position z-normalization → Conv1D (F filters, kernel K, same padding, ReLU)
→ Global max-pool over time → (optional hidden ReLU layer) → Linear (2 classes).
Exported weights: magic 0x434F4E56, d,F,K,H,C; float32 mean[d], std[d], conv_w[F][K], conv_b[F],
  if H: fc1_w[F][H], fc1_b[H], fc2_w[H][C], fc2_b[C] else fc_w[F][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyper-parameters
F = 8          # number of filters
K = 3          # kernel size (odd)
H = 16         # hidden units after pooling (0 = linear)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X.shape
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Per-position normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0) + 1e-6
    Xn = (Xf - mean) / std   # (n, d)

    # Initialize weights
    # Conv: F filters, each K weights
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # After global max-pool we have F features
    if H:
        fc1_w = (rng.uniform(-1, 1, (F, H)) * math.sqrt(6.0 / F)).astype(np.float32)
        fc1_b = np.zeros(H, np.float32)
        fc2_w = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
        fc2_b = np.zeros(C, np.float32)
        params = [conv_w, conv_b, fc1_w, fc1_b, fc2_w, fc2_b]
    else:
        fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
        fc_b = np.zeros(C, np.float32)
        params = [conv_w, conv_b, fc_w, fc_b]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Precompute padded indices for same padding
    pad = (K - 1) // 2
    # For each output position p (0..d-1), the input indices are p - pad .. p - pad + K - 1
    # We'll handle padding by clamping to 0..d-1 (equivalent to zero-padding after normalization)
    idx = np.arange(d)[:, None] - pad + np.arange(K)   # (d, K)
    idx_clipped = np.clip(idx, 0, d - 1)

    def forward(Xb):
        # Xb: (batch, d)
        # Conv: (batch, d, F)
        # We'll do im2col style: (batch, d, K) -> (batch, d, F)
        # Since d=64, K=3, F=8, we can just loop over filters for simplicity and speed in numpy
        batch = Xb.shape[0]
        conv_out = np.zeros((batch, d, F), np.float32)
        for f in range(F):
            w = conv_w[f]   # (K,)
            # For each position p, dot product of Xb[:, idx_clipped[p]] with w
            # Vectorized:
            conv_out[:, :, f] = np.dot(Xb[:, idx_clipped.ravel()].reshape(batch, d, K), w) + conv_b[f]
        # ReLU
        h = np.maximum(conv_out, 0)
        # Global max-pool over time (axis=1)
        pooled = h.max(axis=1)   # (batch, F)
        if H:
            hidden = np.maximum(pooled @ fc1_w + fc1_b, 0)
            logits = hidden @ fc2_w + fc2_b
            return logits, (Xb, conv_out, h, pooled, hidden)
        else:
            logits = pooled @ fc_w + fc_b
            return logits, (Xb, conv_out, h, pooled)

    def backward(logits, yb, cache):
        batch = logits.shape[0]
        # Softmax gradient
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(batch), yb] -= 1.0
        grad_logits = probs / batch   # (batch, C)

        if H:
            Xb, conv_out, h, pooled, hidden = cache
            # fc2
            grad_fc2_w = hidden.T @ grad_logits + L2 * fc2_w
            grad_fc2_b = grad_logits.sum(axis=0)
            grad_hidden = grad_logits @ fc2_w.T
            # ReLU hidden
            grad_hidden[hidden == 0] = 0
            # fc1
            grad_fc1_w = pooled.T @ grad_hidden + L2 * fc1_w
            grad_fc1_b = grad_hidden.sum(axis=0)
            grad_pooled = grad_hidden @ fc1_w.T
            # max-pool backward: only the max positions get gradient
            # h shape (batch, d, F), pooled = max over d
            # We need to find argmax for each batch and filter
            grad_h = np.zeros_like(h)
            for b in range(batch):
                for f in range(F):
                    max_pos = np.argmax(h[b, :, f])
                    grad_h[b, max_pos, f] = grad_pooled[b, f]
            # ReLU conv
            grad_h[conv_out <= 0] = 0
            # Conv backward
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                # grad_conv_w[f] = sum over batch, position of grad_h[:, p, f] * Xb[:, idx_clipped[p]]
                # Vectorized:
                # grad_h[:, :, f] is (batch, d)
                # For each position p, we need Xb[:, idx_clipped[p]]
                # We can do a loop over K (small)
                for k in range(K):
                    idx_k = idx_clipped[:, k]   # (d,)
                    # Xb[:, idx_k] is (batch, d)
                    grad_conv_w[f, k] = np.sum(grad_h[:, :, f] * Xb[:, idx_k])
                grad_conv_b[f] = grad_h[:, :, f].sum()
            return [grad_conv_w, grad_conv_b, grad_fc1_w, grad_fc1_b, grad_fc2_w, grad_fc2_b]
        else:
            Xb, conv_out, h, pooled = cache
            grad_fc_w = pooled.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ fc_w.T
            # max-pool backward
            grad_h = np.zeros_like(h)
            for b in range(batch):
                for f in range(F):
                    max_pos = np.argmax(h[b, :, f])
                    grad_h[b, max_pos, f] = grad_pooled[b, f]
            # ReLU conv
            grad_h[conv_out <= 0] = 0
            # Conv backward
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                for k in range(K):
                    idx_k = idx_clipped[:, k]
                    grad_conv_w[f, k] = np.sum(grad_h[:, :, f] * Xb[:, idx_k])
                grad_conv_b[f] = grad_h[:, :, f].sum()
            return [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

    # Training loop
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s + BATCH]
            Xb = Xn[idx_batch]
            yb = y[idx_batch]
            logits, cache = forward(Xb)
            grads = backward(logits, yb, cache)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, d, F, K, H, C
    header = struct.pack("<6i", 0x434F4E56, d, F, K, H, C)
    out = header
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    if H:
        out += fc1_w.astype("<f4").tobytes()
        out += fc1_b.astype("<f4").tobytes()
        out += fc2_w.astype("<f4").tobytes()
        out += fc2_b.astype("<f4").tobytes()
    else:
        out += fc_w.astype("<f4").tobytes()
        out += fc_b.astype("<f4").tobytes()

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
    if (nw < 24 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], H = hd[4], C = hd[5];
    if (d != 64 || C != 2 || F <= 0 || K <= 0 || K > d || H < 0) {
        fprintf(stderr, "bad header values\n"); return 3;
    }
    // Expected weight size
    long expected = 24
        + 4L * d          // mean
        + 4L * d          // std
        + 4L * F * K      // conv_w
        + 4L * F;         // conv_b
    if (H) {
        expected += 4L * F * H + 4L * H + 4L * H * C + 4L * C;
    } else {
        expected += 4L * F * C + 4L * C;
    }
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 6);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc1_w = conv_b + F;
    const float *fc1_b, *fc2_w, *fc2_b, *fc_w, *fc_b;
    if (H) {
        fc1_b = fc1_w + (long)F * H;
        fc2_w = fc1_b + H;
        fc2_b = fc2_w + (long)H * C;
    } else {
        fc_w = fc1_w;
        fc_b = fc_w + (long)F * C;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Precompute clipped indices for same padding
    int pad = (K - 1) / 2;
    int idx[64][3]; // max K=3, d=64
    for (int p = 0; p < d; p++) {
        for (int k = 0; k < K; k++) {
            int i = p - pad + k;
            if (i < 0) i = 0;
            else if (i >= d) i = d - 1;
            idx[p][k] = i;
        }
    }

    float conv_out[64][8]; // max F=8, d=64
    float pooled[8];
    float hidden[16]; // max H=16
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        float xn[64];
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + (long)f * K;
            float b = conv_b[f];
            for (int p = 0; p < d; p++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    sum += xn[idx[p][kk]] * w[kk];
                }
                conv_out[p][f] = sum > 0 ? sum : 0;
            }
        }

        // Global max-pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[0][f];
            for (int p = 1; p < d; p++) {
                if (conv_out[p][f] > mx) mx = conv_out[p][f];
            }
            pooled[f] = mx;
        }

        if (H) {
            // FC1 + ReLU
            for (int h = 0; h < H; h++) {
                float sum = fc1_b[h];
                for (int f = 0; f < F; f++) {
                    sum += pooled[f] * fc1_w[(long)f * H + h];
                }
                hidden[h] = sum > 0 ? sum : 0;
            }
            // FC2
            for (int c = 0; c < C; c++) {
                float sum = fc2_b[c];
                for (int h = 0; h < H; h++) {
                    sum += hidden[h] * fc2_w[(long)h * C + c];
                }
                logits[c] = sum;
            }
        } else {
            // Linear
            for (int c = 0; c < C; c++) {
                float sum = fc_b[c];
                for (int f = 0; f < F; f++) {
                    sum += pooled[f] * fc_w[(long)f * C + c];
                }
                logits[c] = sum;
            }
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```