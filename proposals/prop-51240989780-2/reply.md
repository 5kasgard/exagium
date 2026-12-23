```hypothesis
Family: label-tconv1d (temporal 1D convolution). Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that per-position linear models miss. A single conv1d layer (8 filters, kernel 3) with global max pooling captures these motifs. Expect >5% accuracy gain over label-linear; if dev accuracy ≤ linear, temporal structure isn't the key signal.
```
```python
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
NUM_FILTERS, KERNEL_SIZE = 8, 3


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
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_norm = (X.astype(np.float32) - mu) / sd

    fan_in = KERNEL_SIZE
    W_conv = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    fan_in2 = NUM_FILTERS
    W_lin = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * math.sqrt(6.0 / fan_in2)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X_norm.shape[0]

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]
            yy = y[idx]
            B = x.shape[0]

            x_pad = np.pad(x, ((0, 0), (1, 1)), mode="constant")
            conv_out = np.zeros((B, d, NUM_FILTERS), np.float32)
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    conv_out[:, :, f] += x_pad[:, k:k + d] * W_conv[f, k]
            conv_out += b_conv
            conv_out = np.maximum(conv_out, 0)
            pooled = conv_out.max(axis=1)
            logits = pooled @ W_lin + b_lin

            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B

            grad_W_lin = pooled.T @ grad_logits + L2 * W_lin
            grad_b_lin = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ W_lin.T

            grad_conv = np.zeros_like(conv_out)
            max_pos = conv_out.argmax(axis=1)
            for b in range(B):
                for f in range(NUM_FILTERS):
                    grad_conv[b, max_pos[b, f], f] = grad_pooled[b, f]
            grad_conv[conv_out == 0] = 0

            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(NUM_FILTERS):
                for k in range(KERNEL_SIZE):
                    grad_W_conv[f, k] = np.sum(x_pad[:, k:k + d] * grad_conv[:, :, f]) + L2 * W_conv[f, k]
                grad_b_conv[f] = np.sum(grad_conv[:, :, f])

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    out = struct.pack("<5i", 0x54434E31, d, NUM_FILTERS, KERNEL_SIZE, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    long expected = 20L + 4L * d * 2 + 4L * F * K + 4L * F + 4L * F * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *mu = (float *)(hd + 5);
    float *sd = mu + d;
    float *W_conv = sd + d;
    float *b_conv = W_conv + F * K;
    float *W_lin = b_conv + F;
    float *b_lin = W_lin + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) x_norm[j] = (xi[j] - mu[j]) / sd[j];
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - 1;
                    float val = (idx >= 0 && idx < d) ? x_norm[idx] : 0.0f;
                    sum += val * W_conv[f * K + kk];
                }
                conv_out[j * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int j = 0; j < d; j++) {
                float v = conv_out[j * F + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_lin[f * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```