```hypothesis
Family: label-cnn1d. A tiny 1D CNN (8 filters, kernel 5, global average pooling, linear head) captures local temporal patterns (spikes, level-shift edges, frequency changes) that a linear model misses. The model has ~66 parameters, so inference is ~2k FLOPs/item — far cheaper than an MLP. If dev accuracy does not exceed label-linear by >0.5 pp, the family is not justified.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100
F, K = 8, 5          # filters, kernel size
PAD = K // 2         # padding to keep length 64
D, C = 64, 2         # input length, classes

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dequantize(bytes_arr):
    # (x+4)/8*255 -> x = byte/255*8 - 4
    return (bytes_arr.astype(np.float32) / 255.0 * 8.0 - 4.0)

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X = dequantize(X_bytes)                     # (N, 64)
    N = X.shape[0]

    rng = np.random.default_rng(SEED)
    # He init
    W_conv = rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32)  # (F, K)
    b_conv = np.zeros(F, np.float32)
    W_fc   = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)  # (F, C)
    b_fc   = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x):
        # x: (B, 64)
        B = x.shape[0]
        # conv1d with padding
        x_pad = np.pad(x, ((0,0),(PAD,PAD)), mode='constant')  # (B, 64+2*pad)
        # im2col
        cols = np.lib.stride_tricks.sliding_window_view(x_pad, K, axis=1)  # (B, 64, K)
        # (B, 64, K) @ (K, F) -> (B, 64, F)
        conv_out = np.einsum('bik,kf->bif', cols, W_conv) + b_conv
        relu_out = np.maximum(conv_out, 0)
        gap = relu_out.mean(axis=1)                 # (B, F)
        logits = gap @ W_fc + b_fc                  # (B, C)
        return conv_out, relu_out, gap, logits

    def backward(x, y, conv_out, relu_out, gap, logits):
        B = x.shape[0]
        # softmax + cross-entropy gradient
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), y] -= 1.0
        grad_logits = probs / B                     # (B, C)

        # fc
        grad_W_fc = gap.T @ grad_logits + L2 * W_fc
        grad_b_fc = grad_logits.sum(axis=0)
        grad_gap  = grad_logits @ W_fc.T            # (B, F)

        # gap
        grad_relu = grad_gap[:, :, None] / 64.0     # (B, F, 1) broadcast to (B, 64, F)

        # relu
        grad_conv = grad_relu * (conv_out > 0)      # (B, 64, F)

        # conv
        x_pad = np.pad(x, ((0,0),(PAD,PAD)), mode='constant')
        cols = np.lib.stride_tricks.sliding_window_view(x_pad, K, axis=1)  # (B, 64, K)
        grad_W_conv = np.einsum('bik,bif->kf', cols, grad_conv) + L2 * W_conv
        grad_b_conv = grad_conv.sum(axis=(0,1))
        # no need for grad_x

        return [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / N))
    for _ in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = X[idx], y[idx]
            conv_out, relu_out, gap, logits = forward(xb)
            grads = backward(xb, yb, conv_out, relu_out, gap, logits)
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, D, C, F, K, then floats in order
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, D, C, F, K)
    blob = b"".join(p.astype("<f4").tobytes() for p in params)
    open(sys.argv[4], "wb").write(header + blob)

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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int D = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (D != 64 || C != 2 || F != 8 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int PAD = K / 2;
    long expected = 20 + 4L * (F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(wb + 20);
    const float *W_conv = p; p += F * K;
    const float *b_conv = p; p += F;
    const float *W_fc   = p; p += F * C;
    const float *b_fc   = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xf[64], xpad[64 + 2 * PAD];
    float conv_out[64][8], relu_out[64][8], gap[8], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }

        // dequantize
        for (int j = 0; j < D; j++) xf[j] = xi[j] / 255.0f * 8.0f - 4.0f;
        // pad
        memset(xpad, 0, sizeof(xpad));
        memcpy(xpad + PAD, xf, D * sizeof(float));

        // conv + relu
        for (int t = 0; t < D; t++) {
            for (int f = 0; f < F; f++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) sum += xpad[t + kk] * W_conv[f * K + kk];
                float v = sum > 0.0f ? sum : 0.0f;
                conv_out[t][f] = sum;
                relu_out[t][f] = v;
            }
        }
        // global average pooling
        for (int f = 0; f < F; f++) {
            float s = 0.0f;
            for (int t = 0; t < D; t++) s += relu_out[t][f];
            gap[f] = s / D;
        }
        // fc
        for (int c = 0; c < C; c++) {
            float s = b_fc[c];
            for (int f = 0; f < F; f++) s += gap[f] * W_fc[f * C + c];
            logits[c] = s;
        }
        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```