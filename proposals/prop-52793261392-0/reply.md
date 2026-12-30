```hypothesis
Family: label-cnn1d (tiny 1D CNN with 8 filters of size 3, global max pooling, linear classifier).
Why: Anomalies are local (spike, level shift, frequency change). Convolution captures local patterns translation-invariantly; max pooling summarizes presence. 8 filters and kernel 3 give ~2k FLOPs/item, comparable to label-linear's lookup cost. Should beat linear on frequency-change anomalies.
Failure: If dev accuracy <= label-linear or instructions/item > 2x label-linear, the family does not improve.
```

```python
"""label-cnn1d: tiny 1D CNN for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: input (64) -> dequantize -> conv1d(8 filters, kernel=3, pad=1) -> ReLU -> global max pool -> linear(2).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format: magic 0x434E4E31, d=64, F=8, K=3, C=2;
float32 conv_w[F*K], conv_b[F], lin_w[C*F], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100
F, K, C = 8, 3, 2  # filters, kernel size, classes
MAGIC = 0x434E4E31  # 'CNN1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # dequantize: (x+4)/8*255 -> x = byte/255*8 - 4
    X = (X_bytes.astype(np.float32) / 255.0) * 8.0 - 4.0  # (n, 64)
    X = X[:, None, :]  # (n, 1, 64)

    rng = np.random.default_rng(SEED)
    # He init for conv (fan_in = 1*K)
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, 1, K)).astype(np.float32))
    conv_b = np.zeros(F, np.float32)
    # linear init (fan_in = F)
    lin_w = (rng.normal(0, math.sqrt(2.0 / F), (C, F)).astype(np.float32))
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (b, 1, 64)
            yy = y[idx]         # (b,)
            b = x.shape[0]

            # forward
            # conv: (b, 1, 64) -> (b, F, 64) with pad=1
            # we implement as matrix multiply for simplicity (small sizes)
            # im2col: (b, 64, 3) -> (b*64, 3)
            x_pad = np.pad(x, ((0,0),(0,0),(1,1)), mode='constant')  # (b,1,66)
            col = np.lib.stride_tricks.sliding_window_view(x_pad, (1, K), axis=(1,2))  # (b,1,64,1,3)
            col = col.reshape(b, 64, K)  # (b, 64, 3)
            # conv_w: (F, 1, K) -> (F, K)
            conv_out = col @ conv_w.reshape(F, K).T + conv_b  # (b, 64, F) -> (b, F, 64)
            conv_out = conv_out.transpose(0, 2, 1)
            relu_out = np.maximum(conv_out, 0)
            pool_out = np.max(relu_out, axis=2)  # (b, F)
            logits = pool_out @ lin_w.T + lin_b   # (b, C)

            # softmax + cross-entropy grad
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = (probs / b).astype(np.float32)  # (b, C)

            # backward
            # lin_w: (C, F), lin_b: (C)
            grad_lin_w = grad_logits.T @ pool_out + L2 * lin_w  # (C, F)
            grad_lin_b = grad_logits.sum(axis=0)                # (C)
            grad_pool = grad_logits @ lin_w                     # (b, F)

            # max pool backward: scatter to max positions
            grad_relu = np.zeros_like(relu_out)  # (b, F, 64)
            max_pos = np.argmax(relu_out, axis=2)  # (b, F)
            for i in range(b):
                for f in range(F):
                    grad_relu[i, f, max_pos[i, f]] = grad_pool[i, f]

            # ReLU backward
            grad_conv = grad_relu * (conv_out > 0)

            # conv backward: grad_conv (b, F, 64) -> grad_conv_w (F, K), grad_conv_b (F)
            grad_conv_b = grad_conv.sum(axis=(0, 2))  # (F)
            # grad_conv_w: for each filter, sum over batch and time of grad_conv * input_patch
            grad_conv_w = np.zeros((F, K), np.float32)
            for f in range(F):
                for k in range(K):
                    # input patch at offset k: x_pad[:, 0, k:k+64] -> (b, 64)
                    patch = x_pad[:, 0, k:k+64]  # (b, 64)
                    grad_conv_w[f, k] = np.sum(grad_conv[:, f, :] * patch) + L2 * conv_w[f, 0, k]

            grads = [grad_conv_w[:, None, :], grad_conv_b, grad_lin_w, grad_lin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    conv_w_flat = conv_w.reshape(F, K).astype("<f4")
    conv_b_flat = conv_b.astype("<f4")
    lin_w_flat = lin_w.astype("<f4")
    lin_b_flat = lin_b.astype("<f4")
    out = struct.pack("<5i", MAGIC, d, F, K, C)
    out += conv_w_flat.tobytes() + conv_b_flat.tobytes() + lin_w_flat.tobytes() + lin_b_flat.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (quantized). Output record: 1 byte (class 0/1).
 * Weights: magic 0x434E4E31, d=64, F=8, K=3, C=2.
 * float32 conv_w[F*K], conv_b[F], lin_w[C*F], lin_b[C]. */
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
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (F * K + F + C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += F * K;
    const float *conv_b = p; p += F;
    const float *lin_w  = p; p += C * F;
    const float *lin_b  = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *input_f = malloc(d * sizeof(float));
    float *conv_out = malloc(F * d * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // dequantize
        for (int j = 0; j < d; j++)
            input_f[j] = (xi[j] / 255.0f) * 8.0f - 4.0f;

        // conv1d with pad=1
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - 1 + kk;
                    if (idx >= 0 && idx < d)
                        sum += input_f[idx] * w[kk];
                }
                conv_out[f * d + t] = sum;
            }
        }

        // ReLU + global max pool
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < d; t++) {
                float v = conv_out[f * d + t];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv > 0 ? maxv : 0;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++)
                sum += pool_out[f] * lin_w[c * F + f];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(input_f); free(conv_out); free(pool_out); free(logits);
    if (x) free(x);
    return 0;
}
```