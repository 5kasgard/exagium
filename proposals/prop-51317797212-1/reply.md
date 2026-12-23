```hypothesis
Family: label-randcnn. Fixed random 1D CNN (8 filters, kernel 3) + ReLU + global average pooling, followed by a linear classifier trained with Adam/L2. The random filters provide nonlinear temporal features (spikes, frequency changes) that a linear model on raw bytes cannot capture. If dev accuracy does not beat label-linear, the random features may be insufficiently expressive or the linear model on raw bytes is already optimal for this task.
```

```python
"""label-randcnn: fixed random 1D CNN features + linear classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (fixed, no tuning split used)
SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
NUM_FILTERS = 8
KERNEL_SIZE = 3
HIDDEN = 0          # 0 = linear on pooled features, >0 adds a ReLU hidden layer
CNN_SEED = 12345    # separate seed for fixed random CNN weights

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
    d = X.shape[1]          # 64
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    cnn_rng = np.random.default_rng(CNN_SEED)

    # Per-position normalization (mean, std) on training data
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std   # (n, d)

    # Fixed random CNN weights: (kernel_size, num_filters)
    fan_in = KERNEL_SIZE
    limit = math.sqrt(6.0 / fan_in)
    W_cnn = cnn_rng.uniform(-limit, limit, (KERNEL_SIZE, NUM_FILTERS)).astype(np.float32)
    b_cnn = np.zeros(NUM_FILTERS, np.float32)

    # Compute CNN features for all training samples
    # Same padding with zeros: output length = d
    # We'll do im2col: for each sample, create (d, KERNEL_SIZE) matrix
    col = np.zeros((n, d, KERNEL_SIZE), np.float32)
    for i in range(d):
        for k in range(KERNEL_SIZE):
            idx = i - KERNEL_SIZE//2 + k
            if 0 <= idx < d:
                col[:, i, k] = Xn[:, idx]
    # Convolution: (n, d, KERNEL_SIZE) @ (KERNEL_SIZE, NUM_FILTERS) -> (n, d, NUM_FILTERS)
    conv = np.einsum('ndk,kf->ndf', col, W_cnn) + b_cnn
    # ReLU
    conv = np.maximum(conv, 0)
    # Global average pooling over time
    Z = conv.mean(axis=1).astype(np.float32)   # (n, NUM_FILTERS)

    # Now train linear (or 1-hidden-layer) classifier on Z
    k = Z.shape[1]   # NUM_FILTERS
    if HIDDEN:
        W1 = (rng.uniform(-1, 1, (k, HIDDEN)) * math.sqrt(6.0 / k)).astype(np.float32)
        b1 = np.zeros(HIDDEN, np.float32)
        W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
        b2 = np.zeros(C, np.float32)
        params = [W1, b1, W2, b2]
    else:
        W1 = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
        b1 = np.zeros(C, np.float32)
        params = [W1, b1]

    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            if HIDDEN:
                a = z @ W1 + b1
                h = np.maximum(a, 0)
                g = softmax_grad(h @ W2 + b2, yy)
                gh = (g @ W2.T) * (a > 0)
                grads = [z.T @ gh + L2 * W1, gh.sum(0),
                         h.T @ g + L2 * W2, g.sum(0)]
            else:
                g = softmax_grad(z @ W1 + b1, yy)
                grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export weights.bin
    # Format: magic, d, num_filters, kernel_size, C, HIDDEN,
    # mean[d], std[d],
    # W_cnn[kernel_size * num_filters], b_cnn[num_filters],
    # classifier weights...
    magic = 0x52434E31  # 'RCN1'
    if HIDDEN:
        W2, b2 = params[2], params[3]
        W1, b1 = params[0], params[1]
        clf_bytes = (W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes() +
                     W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes())
        clf_param_count = k * HIDDEN + HIDDEN + HIDDEN * C + C
    else:
        W1, b1 = params[0], params[1]
        clf_bytes = W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
        clf_param_count = k * C + C

    total_floats = 2*d + KERNEL_SIZE*NUM_FILTERS + NUM_FILTERS + clf_param_count
    header = struct.pack("<6i", magic, d, NUM_FILTERS, KERNEL_SIZE, C, HIDDEN)
    body = (mean.astype("<f4").tobytes() + std.astype("<f4").tobytes() +
            W_cnn.astype("<f4").tobytes() + b_cnn.astype("<f4").tobytes() +
            clf_bytes)
    # Sanity check size
    expected = 24 + 4 * total_floats
    if len(header) + len(body) != expected:
        raise RuntimeError(f"Weight size mismatch: {len(header)+len(body)} != {expected}")

    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(body)

if __name__ == "__main__":
    main()
```

```c
/* label-randcnn inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0 or 1). */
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
    if (nw < 24 || hd[0] != 0x52434E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4], H = hd[5];
    if (d != 64 || F != 8 || K != 3 || C != 2 || H != 0) {
        fprintf(stderr, "unexpected architecture parameters\n"); return 3;
    }
    /* Expected float count: 2*d + K*F + F + (F*C + C) */
    long expected_floats = 2L*d + (long)K*F + F + (long)F*C + C;
    if (nw != 24 + 4L * expected_floats) {
        fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, 24 + 4L*expected_floats);
        return 3;
    }
    const float *ptr = (const float *)(hd + 6);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *W_cnn = ptr; ptr += K * F;
    const float *b_cnn = ptr; ptr += F;
    const float *W_clf = ptr; ptr += F * C;
    const float *b_clf = ptr; ptr += C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* Normalize and compute convolution with same padding (zero) */
        for (int t = 0; t < d; t++) {
            float x_norm = (xi[t] - mean[t]) / std[t];
            for (int f = 0; f < F; f++) {
                float acc = b_cnn[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - K/2 + kk;
                    float val = (idx >= 0 && idx < d) ? (xi[idx] - mean[idx]) / std[idx] : 0.0f;
                    acc += val * W_cnn[kk * F + f];
                }
                conv_out[t * F + f] = acc > 0.0f ? acc : 0.0f; /* ReLU */
            }
        }

        /* Global average pooling */
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[t * F + f];
            pooled[f] = sum / d;
        }

        /* Linear classifier */
        for (int c = 0; c < C; c++) {
            float acc = b_clf[c];
            for (int f = 0; f < F; f++) acc += pooled[f] * W_clf[f * C + c];
            logits[c] = acc;
        }

        /* Argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(conv_out); free(pooled); free(logits);
    if (x) free(x);
    free(wb);
    return 0;
}
```