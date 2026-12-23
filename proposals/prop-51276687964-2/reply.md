```hypothesis
Family: label-cnn1d (tiny 1D CNN: 8 filters, kernel 5, global avg pool, linear head).
Why: Anomalies (spike, level shift, frequency change) are local temporal patterns; convolution shares weights across time and detects them translation-invariantly, while per-position linear (label-linear) cannot. Model has ~10K params (40 KB), inference ~2500 FLOPs/item.
Failure: If dev accuracy <= label-linear, local patterns aren't the key or capacity is too low.
```
```python
import json, math, struct, sys

import numpy as np

F = 8
K = 5
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 50


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    N = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    conv_weight = (rng.uniform(-1, 1, (F, K, 256)) * math.sqrt(6.0 / (K * 256))).astype(np.float32)
    conv_bias = np.zeros(F, dtype=np.float32)
    linear_weight = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    linear_bias = np.zeros(C, dtype=np.float32)

    params = [conv_weight, conv_bias, linear_weight, linear_bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    pad = K // 2
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / N))

    for _ in range(max_epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            xb = X_bytes[idx]
            yy = y[idx]
            B = xb.shape[0]

            xb_pad = np.pad(xb, ((0, 0), (pad, pad)), mode='constant', constant_values=0)
            conv_out = np.zeros((B, d, F), dtype=np.float32)
            for f in range(F):
                acc = conv_bias[f] + np.zeros((B, d), dtype=np.float32)
                for k in range(K):
                    acc += conv_weight[f, k, xb_pad[:, k:k + d]]
                conv_out[:, :, f] = np.maximum(acc, 0)

            pool = conv_out.mean(axis=1)
            logits = pool @ linear_weight + linear_bias

            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B

            grad_linear_weight = pool.T @ grad_logits + L2 * linear_weight
            grad_linear_bias = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ linear_weight.T
            grad_conv_out = grad_pool[:, None, :] / d
            relu_mask = (conv_out > 0).astype(np.float32)
            grad_conv_pre = grad_conv_out * relu_mask
            grad_conv_bias = grad_conv_pre.sum(axis=(0, 1))
            grad_conv_weight = np.zeros_like(conv_weight)
            for f in range(F):
                for k in range(K):
                    bytes_used = xb_pad[:, k:k + d]
                    np.add.at(grad_conv_weight[f, k], bytes_used, grad_conv_pre[:, :, f])
            grad_conv_weight += L2 * conv_weight

            grads = [grad_conv_weight, grad_conv_bias, grad_linear_weight, grad_linear_bias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x434E4E31
    header = struct.pack("<5i", magic, d, F, K, C)
    out = (header +
           conv_weight.astype("<f4").tobytes() +
           conv_bias.astype("<f4").tobytes() +
           linear_weight.astype("<f4").tobytes() +
           linear_bias.astype("<f4").tobytes())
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
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 20 + 4L * ((long)F * K * 256 + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *conv_weight = ptr; ptr += (long)F * K * 256;
    const float *conv_bias = ptr; ptr += F;
    const float *linear_weight = ptr; ptr += (long)F * C;
    const float *linear_bias = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pool_sum = (float *)calloc(F, sizeof(float));
    float *pool_avg = (float *)malloc(F * sizeof(float));
    float *scores = (float *)malloc(C * sizeof(float));
    int pad = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int f = 0; f < F; f++) pool_sum[f] = 0.0f;

        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float sum = conv_bias[f];
                for (int kk = 0; kk < K; kk++) {
                    int pos_idx = j + kk - pad;
                    unsigned char byte_val = 0;
                    if (pos_idx >= 0 && pos_idx < d) byte_val = xi[pos_idx];
                    sum += conv_weight[((long)f * K + kk) * 256 + byte_val];
                }
                if (sum < 0) sum = 0;
                pool_sum[f] += sum;
            }
        }

        for (int f = 0; f < F; f++) pool_avg[f] = pool_sum[f] / d;

        for (int c = 0; c < C; c++) {
            float s = linear_bias[c];
            for (int f = 0; f < F; f++) s += pool_avg[f] * linear_weight[(long)f * C + c];
            scores[c] = s;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(pool_sum); free(pool_avg); free(scores);
    return 0;
}
```