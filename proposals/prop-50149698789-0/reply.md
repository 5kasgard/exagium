```hypothesis
Family: label-cnn1d – a tiny 1D CNN (8 filters, kernel 5, global average pooling, linear head).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a linear per-position model cannot capture; a small convolutional layer detects these efficiently.
Failure: If dev accuracy does not exceed label-linear, or if inference instructions/item exceed label-linear by >20%.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
CONV_FILTERS = 8
KERNEL_SIZE = 5
PAD = KERNEL_SIZE // 2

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
    n, d = X_bytes.shape
    C = card["classes"]
    assert d == 64 and C == 2

    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std

    rng = np.random.default_rng(SEED)
    conv_w = rng.normal(0, math.sqrt(2.0 / (1 * KERNEL_SIZE)), (CONV_FILTERS, 1, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(CONV_FILTERS, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / CONV_FILTERS), (CONV_FILTERS, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X_norm[idx][:, :, None]          # (B, 64, 1)
            y_batch = y[idx]
            B = x.shape[0]

            x_pad = np.pad(x, ((0,0), (PAD, PAD), (0,0)), mode='constant')  # (B, 74, 1)
            conv_out = np.zeros((B, 64, CONV_FILTERS), np.float32)
            for f in range(CONV_FILTERS):
                for k in range(KERNEL_SIZE):
                    conv_out[:, :, f] += x_pad[:, k:k+64, 0] * conv_w[f, 0, k]
            conv_out += conv_b
            relu_out = np.maximum(conv_out, 0)
            pooled = relu_out.mean(axis=1)                 # (B, 8)
            logits = pooled @ fc_w + fc_b                  # (B, 2)

            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), y_batch] -= 1.0
            grad_logits /= B

            grad_fc_w = pooled.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ fc_w.T             # (B, 8)
            grad_relu = grad_pooled[:, None, :] / 64.0     # (B, 1, 8)
            grad_relu *= (relu_out > 0).astype(np.float32)

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(CONV_FILTERS):
                grad_conv_b[f] = grad_relu[:, :, f].sum()
                for k in range(KERNEL_SIZE):
                    grad_conv_w[f, 0, k] = np.sum(x_pad[:, k:k+64, 0] * grad_relu[:, :, f])
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x434E4E31
    header = struct.pack("<5i", magic, d, CONV_FILTERS, KERNEL_SIZE, C)
    out = header
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k>>8 & 255, k>>16 & 255, k>>24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (C < 1 || C > 256 || F < 1 || K < 1 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L*(d + d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_buf[64], conv_out[64][8], pooled[8], scores[2];
    int pad = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            float v = (float)xi[j];
            in_buf[j] = (v - mean[j]) / std[j];
        }

        for (int f = 0; f < F; f++) {
            for (int p = 0; p < d; p++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int pos_in = p + kk - pad;
                    if (pos_in >= 0 && pos_in < d)
                        sum += in_buf[pos_in] * conv_w[f * K + kk];
                }
                conv_out[p][f] = sum > 0 ? sum : 0;
            }
        }

        for (int f = 0; f < F; f++) {
            float s = 0;
            for (int p = 0; p < d; p++) s += conv_out[p][f];
            pooled[f] = s / d;
        }

        for (int c = 0; c < C; c++) {
            float s = fc_b[c];
            for (int f = 0; f < F; f++) s += pooled[f] * fc_w[f * C + c];
            scores[c] = s;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```