```hypothesis
Family: label-cnn1d (1D CNN with global max pooling). The 64-byte windows are normalized per position, then a single 1D convolutional layer (16 filters, kernel 3, ReLU) extracts local anomaly patterns (spikes, shifts, frequency changes). Global max pooling aggregates the strongest response across time, followed by a linear classifier. This captures temporal structure that label-linear misses, while remaining extremely lightweight (≈226 float32 parameters). If dev accuracy does not exceed label-linear by at least 0.5%, the hypothesis fails.
```

```python
import json, struct, sys
import numpy as np

# Hyperparameters
KERNEL_SIZE = 3
NUM_FILTERS = 16
BATCH = 64
EPOCHS = 100
LR = 3e-3
L2 = 1e-4
SEED = 1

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
    assert C == 2
    rng = np.random.default_rng(SEED)

    # Compute per-position mean and std on full training set
    X_float = X.astype(np.float32)
    mean = X_float.mean(axis=0)
    std = X_float.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X_float - mean) / std  # (n, 64)

    # Initialize parameters
    W_conv = rng.normal(0, np.sqrt(2.0 / KERNEL_SIZE), (NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    W_out = rng.normal(0, np.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C)).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X_norm[idx]
            y_batch = y[idx]
            B = len(idx)

            # Forward
            x_pad = np.pad(x_batch, ((0,0), (1,1)), mode='constant')
            x_win = np.lib.stride_tricks.sliding_window_view(x_pad, KERNEL_SIZE, axis=1)
            conv = np.einsum('bik, fk -> bfi', x_win, W_conv) + b_conv[None, :, None]
            conv_relu = np.maximum(conv, 0)
            pool = conv_relu.max(axis=2)
            argmax = conv_relu.argmax(axis=2)
            logits = pool @ W_out + b_out
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # Backward
            grad_logits = probs
            grad_logits[np.arange(B), y_batch] -= 1.0
            grad_logits /= B

            grad_W_out = pool.T @ grad_logits
            grad_b_out = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ W_out.T

            grad_conv_relu = np.zeros_like(conv_relu)
            b_idx = np.arange(B)[:, None]
            f_idx = np.arange(NUM_FILTERS)[None, :]
            grad_conv_relu[b_idx, f_idx, argmax] = grad_pool

            grad_conv = grad_conv_relu * (conv > 0)

            grad_W_conv = np.einsum('bfi, bik -> fk', grad_conv, x_win)
            grad_b_conv = grad_conv.sum(axis=(0,2))
            grad_x_win = np.einsum('bfi, fk -> bik', grad_conv, W_conv)

            grad_x_pad = np.zeros_like(x_pad)
            for k in range(KERNEL_SIZE):
                grad_x_pad[:, k:k+64] += grad_x_win[:, :, k]
            # grad_x_norm not needed for parameter updates

            grad_W_conv += L2 * W_conv
            grad_W_out += L2 * W_out

            grads = [grad_W_conv, grad_b_conv, grad_W_out, grad_b_out]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, KERNEL_SIZE, NUM_FILTERS, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* 1D CNN with global max pooling for anomaly detection: ./infer weights.bin in.rec N
 * Each input record is 64 bytes; output is one byte, the argmax class. */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 3 || F != 16 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20 + 4L * (d + d + F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *mean = (float *)(hd + 5);
    float *std = mean + d;
    float *W_conv = std + d;
    float *b_conv = W_conv + F * K;
    float *W_out = b_conv + F;
    float *b_out = W_out + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float x_norm[64];
    float x_pad[66];
    float conv[16][64];
    float pool[16];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }
        x_pad[0] = 0.0f;
        memcpy(x_pad + 1, x_norm, d * sizeof(float));
        x_pad[d + 1] = 0.0f;
        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int j = 0; j < d; j++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += x_pad[j + kk] * W_conv[f * K + kk];
                }
                float val = sum > 0.0f ? sum : 0.0f;
                conv[f][j] = val;
                if (val > max_val) max_val = val;
            }
            pool[f] = max_val;
        }
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int f = 0; f < F; f++) {
                sum += pool[f] * W_out[f * C + c];
            }
            logits[c] = sum;
        }
        unsigned char best = 0;
        if (logits[1] > logits[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```