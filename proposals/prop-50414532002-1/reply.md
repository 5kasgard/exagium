```hypothesis
Family: label-conv1d – a 1D convolution (16 filters, kernel 5) with global max-pooling and a linear head.  
Why: anomalies are local (spike, step, frequency change) so a small receptive field captures them; max-pooling gives translation invariance.  
Failure: if dev accuracy does not beat label-linear by ≥0.5% (absolute) the extra complexity is not justified.
```

```python
"""label-conv1d: 1D conv + max-pool + linear for anomaly detection.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
F = 16          # number of filters
K = 5           # kernel size
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
C = 2           # classes (fixed by task)
PAD = K // 2    # same padding

rng = np.random.default_rng(SEED)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-position z-score normalization (same as label-linear)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z = (X.astype(np.float32) - mean) / std   # (n, d)

    # Initialize parameters
    conv_W = rng.uniform(-1, 1, (F, K)).astype(np.float32) * math.sqrt(6.0 / K)
    conv_b = np.zeros(F, dtype=np.float32)
    linear_W = rng.uniform(-1, 1, (F, C)).astype(np.float32) * math.sqrt(6.0 / F)
    linear_b = np.zeros(C, dtype=np.float32)

    params = [conv_W, conv_b, linear_W, linear_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Pre-padded version of Z for convolution (pad with zeros = normalized mean)
    Z_pad = np.pad(Z, ((0, 0), (PAD, PAD)), mode='constant')   # (n, d + 2*PAD)

    def forward(z_pad):
        # z_pad: (batch, d+2*PAD)
        bsz = z_pad.shape[0]
        # Convolution: (batch, d, F)
        conv_out = np.zeros((bsz, d, F), dtype=np.float32)
        for f in range(F):
            w = conv_W[f]
            for k in range(K):
                conv_out[:, :, f] += z_pad[:, k:k+d] * w[k]
            conv_out[:, :, f] += conv_b[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global max pooling over time -> (batch, F)
        pooled = conv_out.max(axis=1)
        # Linear
        logits = pooled @ linear_W + linear_b   # (batch, C)
        return conv_out, pooled, logits

    def softmax_grad(logits, y_idx):
        # logits: (batch, C), y_idx: (batch,)
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(y_idx)), y_idx] -= 1.0
        return probs / len(y_idx)   # (batch, C)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z_pad = Z_pad[idx]
            yy = y[idx]

            # Forward
            conv_out, pooled, logits = forward(z_pad)

            # Loss gradient
            g_logits = softmax_grad(logits, yy)          # (batch, C)

            # Backprop linear
            g_linear_W = pooled.T @ g_logits + L2 * linear_W
            g_linear_b = g_logits.sum(axis=0)

            # Backprop pooling: gradient flows only to max positions
            g_pooled = g_logits @ linear_W.T              # (batch, F)
            g_conv_out = np.zeros_like(conv_out)
            # For each filter, find max positions per sample
            for f in range(F):
                max_pos = conv_out[:, :, f].argmax(axis=1)
                g_conv_out[np.arange(len(idx)), max_pos, f] = g_pooled[:, f]

            # Backprop ReLU
            g_conv_out[conv_out <= 0] = 0.0

            # Backprop convolution
            g_conv_W = np.zeros_like(conv_W)
            g_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                for k in range(K):
                    g_conv_W[f, k] = (g_conv_out[:, :, f] * z_pad[:, k:k+d]).sum() + L2 * conv_W[f, k]
                g_conv_b[f] = g_conv_out[:, :, f].sum()

            grads = [g_conv_W, g_conv_b, g_linear_W, g_linear_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, C, F, K, mean[d], std[d], conv_W[F][K], conv_b[F], linear_W[F][C], linear_b[C]
    magic = 0x434F4E31  # "CON1"
    header = struct.pack("<5i", magic, d, C, F, K)
    body = (mean.tobytes() + std.tobytes() +
            conv_W.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            linear_W.astype("<f4").tobytes() + linear_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    int PAD = K/2;
    if (d != 64 || C != 2 || F != 16 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L*d*2 + 4L*F*K + 4L*F + 4L*F*C + 4L*C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_W = std + d;
    const float *conv_b = conv_W + (long)F * K;
    const float *linear_W = conv_b + F;
    const float *linear_b = linear_W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution with zero padding (same)
        for (int f = 0; f < F; f++) {
            const float *w = conv_W + (long)f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - PAD;
                    if (idx >= 0 && idx < d) sum += xnorm[idx] * w[kk];
                }
                conv_out[t * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // Global max pooling
        for (int f = 0; f < F; f++) {
            float mx = -1e30f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[t * F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = linear_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * linear_W[(long)f * C + c];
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