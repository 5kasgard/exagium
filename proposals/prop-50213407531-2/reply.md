```hypothesis
Family: label-conv1d. A 1D CNN (kernel 5, 8 channels) with global average pooling captures local temporal anomalies (spikes, level shifts, frequency changes) in quantized sinusoids better than per-position linear models. The smooth sinusoidal structure makes convolutions effective at detecting deviations. If dev accuracy does not exceed label-linear by >1%, the family fails.
```
```python
import json, math, struct, sys
import numpy as np

KERNEL_SIZE = 5
CHANNELS = 8
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
MAGIC = 0x434F4E31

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
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X_bytes.shape
    assert d == 64
    C = card["classes"]
    assert C == 2

    rng = np.random.default_rng(SEED)

    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std

    fan_in = KERNEL_SIZE
    conv_W = rng.normal(0, math.sqrt(2.0 / fan_in), (CHANNELS, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(CHANNELS, np.float32)
    fan_in_lin = CHANNELS
    lin_W = rng.normal(0, math.sqrt(2.0 / fan_in_lin), (CHANNELS, C)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, lin_W, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X_norm[idx]
            y_batch = y[idx]
            B = len(idx)

            out_len = d - KERNEL_SIZE + 1
            conv_out = np.zeros((B, out_len, CHANNELS), np.float32)
            for c in range(CHANNELS):
                for k in range(KERNEL_SIZE):
                    conv_out[:, :, c] += x_batch[:, k:k+out_len] * conv_W[c, k]
                conv_out[:, :, c] += conv_b[c]
            conv_out = np.maximum(conv_out, 0)

            pooled = conv_out.mean(axis=1)
            logits = pooled @ lin_W + lin_b

            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), y_batch] -= 1.0
            grad_logits /= B

            grad_lin_W = pooled.T @ grad_logits
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ lin_W.T

            grad_conv_out = grad_pooled[:, None, :] / out_len
            grad_conv_out = grad_conv_out * (conv_out > 0)

            grad_conv_W = np.zeros_like(conv_W)
            grad_conv_b = np.zeros_like(conv_b)
            for c in range(CHANNELS):
                grad_conv_b[c] = grad_conv_out[:, :, c].sum()
                for k in range(KERNEL_SIZE):
                    grad_conv_W[c, k] = (grad_conv_out[:, :, c] * x_batch[:, k:k+out_len]).sum()

            grad_conv_W += L2 * conv_W
            grad_lin_W += L2 * lin_W

            grads = [grad_conv_W, grad_conv_b, grad_lin_W, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m = beta1 * m + (1 - beta1) * gr
                v = beta2 * v + (1 - beta2) * (gr * gr)
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)
                state[i] = (m, v)

    header = struct.pack("<5i", MAGIC, d, KERNEL_SIZE, CHANNELS, C)
    body = mean.astype("<f4").tobytes() + std.astype("<f4").tobytes()
    body += conv_W.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    body += lin_W.astype("<f4").tobytes() + lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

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
    uint32_t k = buf[*pos] | (buf[*pos + 1] << 8) | (buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wbuf = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 20 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1];
    int kernel_size = hd[2];
    int channels = hd[3];
    int C = hd[4];
    if (d != 64 || kernel_size != 5 || channels != 8 || C != 2) {
        fprintf(stderr, "unexpected architecture params\n"); return 3;
    }
    long expected = 20 + 4L * (d * 2 + channels * kernel_size + channels + channels * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    float *ptr = (float *)(hd + 5);
    float *mean = ptr; ptr += d;
    float *std = ptr; ptr += d;
    float *conv_W = ptr; ptr += channels * kernel_size;
    float *conv_b = ptr; ptr += channels;
    float *lin_W = ptr; ptr += channels * C;
    float *lin_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    int out_len = d - kernel_size + 1;
    float *conv_out = malloc(out_len * channels * sizeof(float));
    float *pooled = malloc(channels * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        for (int c = 0; c < channels; c++) {
            for (int t = 0; t < out_len; t++) {
                float sum = conv_b[c];
                for (int kk = 0; kk < kernel_size; kk++) {
                    sum += x_norm[t + kk] * conv_W[c * kernel_size + kk];
                }
                conv_out[t * channels + c] = sum > 0 ? sum : 0;
            }
        }

        for (int c = 0; c < channels; c++) {
            float sum = 0;
            for (int t = 0; t < out_len; t++) {
                sum += conv_out[t * channels + c];
            }
            pooled[c] = sum / out_len;
        }

        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int ch = 0; ch < channels; ch++) {
                sum += pooled[ch] * lin_W[ch * C + c];
            }
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```