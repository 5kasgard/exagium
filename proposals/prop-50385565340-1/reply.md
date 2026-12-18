```hypothesis
Family: label-cnn1d (1D CNN with 8 filters, kernel 5, global max pooling, linear head).
Why: Anomalies are local temporal patterns (spikes, shifts, frequency changes) that a linear model on per-position features cannot capture; a small CNN learns translation-invariant detectors.
Failure: If dev accuracy does not exceed label-linear by ≥1% (or matches at higher CPU cost), the family is not justified.
```

```python
import json, math, struct, sys
import numpy as np

NUM_FILTERS = 8
KERNEL_SIZE = 5
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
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
    d = X.shape[1]
    assert d == 64 and C == 2
    rng = np.random.default_rng(SEED)

    # Per-position normalization
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z = ((X.astype(np.float32) - mean) / std)  # (n, d)

    # Initialize parameters
    fan_in = KERNEL_SIZE
    conv_w = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    fan_in_lin = NUM_FILTERS
    linear_w = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * math.sqrt(6.0 / fan_in_lin)).astype(np.float32)
    linear_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, linear_w, linear_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Z.shape[0]
    pad = KERNEL_SIZE // 2
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]  # (B, d)
            yy = y[idx]
            B = z.shape[0]

            # Forward conv with padding
            z_pad = np.pad(z, ((0,0), (pad, pad)), mode='constant')
            conv_out = np.zeros((B, d, NUM_FILTERS), np.float32)
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    conv_out[:, :, f] += z_pad[:, k:k+d] * conv_w[f, k]
            conv_out += conv_b
            relu_out = np.maximum(conv_out, 0)
            # Global max pooling (first max wins)
            argmax = relu_out.argmax(axis=1)  # (B, F)
            pool_out = relu_out[np.arange(B)[:,None], argmax, np.arange(NUM_FILTERS)]  # (B, F)
            # Linear
            logits = pool_out @ linear_w + linear_b  # (B, C)
            # Softmax cross-entropy
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs.copy()
            grad_logits[np.arange(B), yy] -= 1.0
            grad_logits /= B

            # Backward linear
            grad_linear_w = pool_out.T @ grad_logits + L2 * linear_w
            grad_linear_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ linear_w.T  # (B, F)

            # Backward max pooling
            grad_relu = np.zeros_like(relu_out)
            for b in range(B):
                for f in range(NUM_FILTERS):
                    grad_relu[b, argmax[b, f], f] = grad_pool[b, f]

            # Backward ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backward conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_conv.sum(axis=(0,1))
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    grad_conv_w[f, k] = (z_pad[:, k:k+d] * grad_conv[:, :, f]).sum()
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_linear_w, grad_linear_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, NUM_FILTERS, KERNEL_SIZE, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += linear_w.astype("<f4").tobytes()
    out += linear_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (C != 2 || d != 64 || K != 5 || F != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (2L*d + (long)F*K + F + (long)F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *linear_w = conv_b + F;
    const float *linear_b = linear_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *input_norm = malloc(d * sizeof(float));
    float *max_pool = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));
    int pad = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            input_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Convolution + ReLU + max pooling
        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int p = 0; p < d; p++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = p + kk - pad;
                    if (idx >= 0 && idx < d) {
                        acc += input_norm[idx] * conv_w[f * K + kk];
                    }
                }
                float relu = acc > 0.0f ? acc : 0.0f;
                if (relu > max_val) max_val = relu;
            }
            max_pool[f] = max_val;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float acc = linear_b[c];
            for (int f = 0; f < F; f++) {
                acc += max_pool[f] * linear_w[f * C + c];
            }
            scores[c] = acc;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```