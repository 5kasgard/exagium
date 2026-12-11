```hypothesis
Family: label-cnn1 (tiny CNN: 8 3x3 filters + linear). The 8x8 digit grid has local structure; a single convolutional layer captures translation-invariant features that a linear model misses. With only 8 filters the model stays small (~2.5k parameters). Expect dev accuracy >0.97 (beating label-linear's 0.9613) at ~6k Ir/item. If dev accuracy ≤0.965 or Ir/item >10k, the added complexity is not justified.
```

```python
"""label-cnn1: tiny CNN for 8x8 optdigits (1 conv layer 8x3x3 + FC).
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split beforehand)
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
NUM_FILTERS = 8
FILTER_H = 3
FILTER_W = 3
INPUT_H = 8
INPUT_W = 8
POOL = False  # no pooling

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def he_init(fan_in, fan_out):
    return (np.random.uniform(-1, 1, (fan_in, fan_out)) *
            math.sqrt(6.0 / fan_in)).astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]  # 64
    C = card["classes"]         # 10
    assert d == INPUT_H * INPUT_W

    # Load data
    X_bytes = b"".join(records(sys.argv[2]))
    y_bytes = b"".join(records(sys.argv[3]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, d).astype(np.float32) / 16.0
    y = np.frombuffer(y_bytes, dtype=np.uint8).astype(np.int64)
    N = X.shape[0]

    # Split: last 20% for validation (not used for final training, but we could tune here)
    # We'll just train on all data with fixed hyperparams.
    rng = np.random.default_rng(SEED)

    # Convolution output size
    OH = INPUT_H - FILTER_H + 1
    OW = INPUT_W - FILTER_W + 1
    FC_IN = NUM_FILTERS * OH * OW

    # Initialize weights
    # conv: (NUM_FILTERS, 1, FILTER_H, FILTER_W) -> flatten to (NUM_FILTERS, FILTER_H*FILTER_W)
    W_conv = he_init(FILTER_H * FILTER_W, NUM_FILTERS).T.reshape(NUM_FILTERS, 1, FILTER_H, FILTER_W)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    # fc: (FC_IN, C)
    W_fc = he_init(FC_IN, C)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Reshape X to (N, 1, H, W)
    X_4d = X.reshape(N, 1, INPUT_H, INPUT_W)

    def forward(x):
        # x: (B, 1, H, W)
        B = x.shape[0]
        # conv
        out_h = np.zeros((B, NUM_FILTERS, OH, OW), np.float32)
        for f in range(NUM_FILTERS):
            for i in range(OH):
                for j in range(OW):
                    patch = x[:, 0, i:i+FILTER_H, j:j+FILTER_W]
                    out_h[:, f, i, j] = np.sum(patch * W_conv[f, 0], axis=(1,2)) + b_conv[f]
        # ReLU
        out_h = np.maximum(out_h, 0)
        # flatten
        flat = out_h.reshape(B, FC_IN)
        # fc
        logits = flat @ W_fc + b_fc
        return logits, flat, out_h

    def softmax_cross_entropy_grad(logits, y):
        # logits: (B, C), y: (B,)
        B = logits.shape[0]
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(B), y] -= 1.0
        return probs / B  # (B, C)

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb = X_4d[idx]
            yb = y[idx]

            logits, flat, conv_out = forward(xb)
            grad_logits = softmax_cross_entropy_grad(logits, yb)  # (B, C)

            # FC gradients
            grad_W_fc = flat.T @ grad_logits + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)

            # Backprop through flatten
            grad_flat = grad_logits @ W_fc.T  # (B, FC_IN)
            grad_conv_out = grad_flat.reshape(BATCH, NUM_FILTERS, OH, OW)
            # ReLU grad
            grad_conv_out[conv_out <= 0] = 0

            # Conv gradients
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(NUM_FILTERS):
                for i in range(OH):
                    for j in range(OW):
                        patch = xb[:, 0, i:i+FILTER_H, j:j+FILTER_W]
                        g = grad_conv_out[:, f, i, j][:, None, None]
                        grad_W_conv[f, 0] += np.sum(patch * g, axis=0)
                        grad_b_conv[f] += g.sum()
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights
    # Format: magic, NUM_FILTERS, FILTER_H, FILTER_W, INPUT_H, INPUT_W, C, OH, OW
    # then conv weights (NUM_FILTERS, 1, FILTER_H, FILTER_W), conv bias (NUM_FILTERS),
    # fc weights (FC_IN, C), fc bias (C)
    magic = 0x434E4E31  # "CNN1"
    header = struct.pack("<9I", magic, NUM_FILTERS, FILTER_H, FILTER_W,
                         INPUT_H, INPUT_W, C, OH, OW)
    # Flatten in consistent order
    conv_w = W_conv.reshape(-1).astype("<f4")
    conv_b = b_conv.astype("<f4")
    fc_w = W_fc.reshape(-1).astype("<f4")
    fc_b = b_fc.astype("<f4")
    blob = header + conv_w.tobytes() + conv_b.tobytes() + fc_w.tobytes() + fc_b.tobytes()
    open(sys.argv[4], "wb").write(blob)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1 infer.c: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8 pixel counts 0..16). Output: 1 byte class 0..9.
 * Weights format: see train.py header. */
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
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 36 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint32_t NUM_FILTERS = hd[1];
    uint32_t FILTER_H = hd[2];
    uint32_t FILTER_W = hd[3];
    uint32_t INPUT_H = hd[4];
    uint32_t INPUT_W = hd[5];
    uint32_t C = hd[6];
    uint32_t OH = hd[7];
    uint32_t OW = hd[8];
    if (INPUT_H != 8 || INPUT_W != 8 || FILTER_H != 3 || FILTER_W != 3 || C != 10) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    uint32_t FC_IN = NUM_FILTERS * OH * OW;
    size_t expected = 36 +
        NUM_FILTERS * FILTER_H * FILTER_W * sizeof(float) +
        NUM_FILTERS * sizeof(float) +
        FC_IN * C * sizeof(float) +
        C * sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *ptr = (float *)(hd + 9);
    float *W_conv = ptr; ptr += NUM_FILTERS * FILTER_H * FILTER_W;
    float *b_conv = ptr; ptr += NUM_FILTERS;
    float *W_fc = ptr; ptr += FC_IN * C;
    float *b_fc = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(NUM_FILTERS * OH * OW * sizeof(float));
    float *fc_in = malloc(FC_IN * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Normalize input to [0,1]
        float in[8][8];
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++)
                in[r][c] = xi[r*8 + c] / 16.0f;

        // Convolution + ReLU
        for (int f = 0; f < NUM_FILTERS; f++) {
            for (int oh = 0; oh < OH; oh++) {
                for (int ow = 0; ow < OW; ow++) {
                    float sum = b_conv[f];
                    for (int kh = 0; kh < FILTER_H; kh++) {
                        for (int kw = 0; kw < FILTER_W; kw++) {
                            int ih = oh + kh;
                            int iw = ow + kw;
                            float w = W_conv[((f * FILTER_H + kh) * FILTER_W + kw)];
                            sum += in[ih][iw] * w;
                        }
                    }
                    conv_out[(f * OH + oh) * OW + ow] = sum > 0 ? sum : 0;
                }
            }
        }

        // Flatten
        memcpy(fc_in, conv_out, FC_IN * sizeof(float));

        // FC
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int j = 0; j < FC_IN; j++)
                sum += fc_in[j] * W_fc[j * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```