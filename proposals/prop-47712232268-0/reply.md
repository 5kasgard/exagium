```hypothesis
Family: label-conv1 (single 3x3 conv + global average pooling + linear).
Why: 8x8 digit images have strong local spatial structure (strokes, loops) that fully-connected models ignore. A tiny conv layer (8 filters) captures translation-invariant features with ~170 parameters — far fewer than label-mlp16 (~1200) — so it should beat label-linear (0.961) at lower CPU cost.
Failure signal: dev accuracy ≤ 0.961 or instructions/item ≥ label-mlp16 (8685).
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters chosen on last 20% of train.in (tuning split)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
N_FILTERS = 8
FILTER_SIZE = 3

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
    n = X.shape[0]

    # Reshape to 8x8 and normalize to [0,1]
    X_img = X.reshape(n, 8, 8).astype(np.float32) / 16.0

    rng = np.random.default_rng(SEED)

    # Conv weights: (N_FILTERS, 3, 3), He init for ReLU
    W_conv = rng.normal(0, math.sqrt(2.0 / (FILTER_SIZE * FILTER_SIZE)), (N_FILTERS, FILTER_SIZE, FILTER_SIZE)).astype(np.float32)
    b_conv = np.zeros(N_FILTERS, np.float32)

    # Linear weights: (N_FILTERS, C)
    W_lin = rng.normal(0, math.sqrt(2.0 / N_FILTERS), (N_FILTERS, C)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X_img[idx]          # (B, 8, 8)
            y_batch = y[idx]
            B = len(idx)

            # Forward
            x_pad = np.pad(x_batch, ((0,0),(1,1),(1,1)), mode='constant')  # (B, 10, 10)
            conv_out = np.zeros((B, 8, 8, N_FILTERS), np.float32)
            for f in range(N_FILTERS):
                for i in range(8):
                    for j in range(8):
                        patch = x_pad[:, i:i+3, j:j+3]
                        conv_out[:, i, j, f] = np.sum(patch * W_conv[f], axis=(1,2)) + b_conv[f]

            relu_out = np.maximum(conv_out, 0)
            gap_out = relu_out.mean(axis=(1,2))                     # (B, N_FILTERS)
            logits = gap_out @ W_lin + b_lin                        # (B, C)

            # Softmax cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), y_batch] -= 1.0
            grad_logits = probs / B                                 # (B, C)

            # Backward linear
            grad_W_lin = gap_out.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)

            # Backward GAP
            grad_gap = grad_logits @ W_lin.T                        # (B, N_FILTERS)
            grad_relu = grad_gap[:, None, None, :] / 64.0           # (B, 1, 1, N_FILTERS)

            # Backward ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backward Conv
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(N_FILTERS):
                for i in range(8):
                    for j in range(8):
                        patch = x_pad[:, i:i+3, j:j+3]
                        grad_f = grad_conv[:, i, j, f][:, None, None]
                        grad_W_conv[f] += np.sum(patch * grad_f, axis=0)
                grad_b_conv[f] = grad_conv[:, :, :, f].sum()
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export: magic, d, H, C, filter_size, then weights
    out = struct.pack("<5i", 0x434F4E56, 64, N_FILTERS, C, FILTER_SIZE)
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_lin.astype("<f4").tobytes()
    out += b_lin.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], FS = hd[4];
    if (d != 64 || FS != 3 || C < 1 || C > 256 || H < 1 || H > 256) {
        fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 20L + (long)H * 9 * 4 + (long)H * 4 + (long)H * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + (long)H * 9;
    const float *W_lin = b_conv + H;
    const float *b_lin = W_lin + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float gap_sum[256];
    float logits[256];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        for (int f = 0; f < H; f++) gap_sum[f] = 0.0f;

        for (int f = 0; f < H; f++) {
            const float *wf = W_conv + f * 9;
            float bf = b_conv[f];
            for (int y = 0; y < 8; y++) {
                for (int x_ = 0; x_ < 8; x_++) {
                    float sum = bf;
                    for (int dy = 0; dy < 3; dy++) {
                        int iy = y + dy - 1;
                        for (int dx = 0; dx < 3; dx++) {
                            int ix = x_ + dx - 1;
                            float val = 0.0f;
                            if (iy >= 0 && iy < 8 && ix >= 0 && ix < 8)
                                val = xi[iy * 8 + ix] / 16.0f;
                            sum += val * wf[dy * 3 + dx];
                        }
                    }
                    if (sum > 0.0f) gap_sum[f] += sum;
                }
            }
        }

        for (int f = 0; f < H; f++) gap_sum[f] /= 64.0f;

        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < H; f++)
                sum += gap_sum[f] * W_lin[(long)f * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```