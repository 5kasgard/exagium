```hypothesis
Family: anocnn — a tiny 1D CNN (8 filters, kernel 5, global avg pool, linear head) for 64-sample anomaly windows.
Why: Anomalies are local (spike), sustained (level shift), or spectral (frequency change); a small conv layer learns shift-invariant detectors for these patterns better than per-position linear models, while staying extremely fast (≈2.5k MACs/item) and small (≈264 B weights).
Failure signal: Dev accuracy ≤ label-linear (0.9695) or instructions/item > 10k would show the architecture is mismatched or too heavy.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 42, 1e-3, 1e-4, 32, 50
N_FILTERS, KERNEL_SIZE = 8, 5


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
    d = card["input"]["bytes"]  # 64

    # Normalize to [-1, 1]
    X = (X.astype(np.float32) - 127.5) / 127.5

    rng = np.random.default_rng(SEED)

    # Conv: [out_ch, in_ch, k] -> [8, 1, 5]
    W_conv = rng.normal(0, math.sqrt(2.0 / (1 * KERNEL_SIZE)), (N_FILTERS, 1, KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(N_FILTERS, np.float32)
    # Dense: [8, 2]
    W_dense = rng.normal(0, math.sqrt(2.0 / N_FILTERS), (N_FILTERS, C)).astype(np.float32)
    b_dense = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_dense, b_dense]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    N = X.shape[0]
    for _ in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]  # [B, 64]
            yy = y[idx]
            B = x.shape[0]

            # Pad for same-length conv (kernel=5, pad=2)
            x_pad = np.pad(x, ((0, 0), (2, 2)), mode="constant")  # [B, 68]
            # Im2col via sliding window
            patches = np.lib.stride_tricks.sliding_window_view(x_pad, KERNEL_SIZE, axis=1)  # [B, 64, 5]

            # Conv forward
            Wc = W_conv[:, 0, :].T  # [5, 8]
            conv_out = patches @ Wc + b_conv  # [B, 64, 8]
            h = np.maximum(conv_out, 0)  # ReLU

            # Global average pool
            pooled = h.mean(axis=1)  # [B, 8]

            # Dense forward
            logits = pooled @ W_dense + b_dense  # [B, 2]

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), yy] -= 1.0
            grad_logits /= B

            # Dense grads
            grad_W_dense = pooled.T @ grad_logits + L2 * W_dense  # [8, 2]
            grad_b_dense = grad_logits.sum(axis=0)  # [2]

            # Pool grad -> [B, 8]
            grad_pooled = grad_logits @ W_dense.T

            # ReLU grad + avg pool grad
            grad_h = (grad_pooled[:, None, :] / d) * (h > 0)  # [B, 64, 8]

            # Conv grads
            grad_Wc = patches.transpose(0, 2, 1) @ grad_h  # [B, 5, 8] summed over B
            grad_Wc = grad_Wc.sum(axis=0).T + L2 * W_conv[:, 0, :]  # [8, 5]
            grad_b_conv = grad_h.sum(axis=(0, 1))  # [8]
            grad_W_conv = grad_Wc[:, None, :]  # [8, 1, 5]

            grads = [grad_W_conv, grad_b_conv, grad_W_dense, grad_b_dense]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export: magic, d, C, n_filters, kernel_size, then flat arrays
    header = struct.pack("<5i", 0x414E4F43, d, C, N_FILTERS, KERNEL_SIZE)
    body = (
        W_conv[:, 0, :].astype("<f4").tobytes() +  # [8, 5]
        b_conv.astype("<f4").tobytes() +
        W_dense.astype("<f4").tobytes() +          # [8, 2] row-major
        b_dense.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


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
    if (nw < 20 || hd[0] != 0x414E4F43) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], n_filters = hd[3], kernel_size = hd[4];
    if (d != 64 || C != 2 || n_filters != 8 || kernel_size != 5) {
        fprintf(stderr, "unexpected architecture\n"); return 3;
    }
    long expected = 20 + (long)(n_filters * kernel_size + n_filters + n_filters * C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_conv = (const float *)(hd + 5);           // [n_filters, kernel_size]
    const float *b_conv = W_conv + n_filters * kernel_size;
    const float *W_dense = b_conv + n_filters;               // [n_filters, C] row-major
    const float *b_dense = W_dense + n_filters * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float x_f[64];
    float x_pad[68];
    float conv_out[64][8];
    float pooled[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) x_f[j] = (xi[j] - 127.5f) / 127.5f;

        x_pad[0] = 0.0f; x_pad[1] = 0.0f;
        for (int j = 0; j < d; j++) x_pad[j + 2] = x_f[j];
        x_pad[d + 2] = 0.0f; x_pad[d + 3] = 0.0f;

        for (int f = 0; f < n_filters; f++) {
            const float *w = W_conv + f * kernel_size;
            for (int t = 0; t < d; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < kernel_size; kk++) sum += x_pad[t + kk] * w[kk];
                conv_out[t][f] = sum;
            }
        }

        for (int f = 0; f < n_filters; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[t][f];
                if (v < 0.0f) v = 0.0f;
                sum += v;
            }
            pooled[f] = sum / d;
        }

        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < n_filters; f++) sum += pooled[f] * W_dense[f * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```