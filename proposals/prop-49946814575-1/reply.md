```hypothesis
Family: label-conv1d (tiny 1D CNN with global max pooling). The anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a small convolutional kernel can detect better than per-position linear weights. With 8 filters of width 5, the model has ~200 parameters and ~2k multiply-adds per item, so it should beat label-linear on accuracy while staying very fast. Failure would be dev accuracy ≤ label-linear or instructions per item > 2× label-linear.
```
```python
"""label-conv1d: tiny 1D CNN for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score → Conv1D(8 filters, kernel=5, padding='same') → ReLU → GlobalMaxPool → Linear(2).
Deterministic Adam, fixed seed, single thread. Exports: magic, d, C, F, K, means[64], stds[64], conv_w[F*K], conv_b[F], fc_w[C*F], fc_b[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

FILTERS = 8
KERNEL = 5
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 50
MAGIC = 0x434F4E56  # 'CONV'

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
    d, C = X.shape[1], card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)
    # per-position z-score
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xn = ((X - mean) / std).astype(np.float32)  # (n, d)

    # He init for conv
    conv_w = (rng.normal(0, math.sqrt(2.0 / KERNEL), (FILTERS, KERNEL)).astype(np.float32))
    conv_b = np.zeros(FILTERS, np.float32)
    # Xavier for fc
    fc_w = (rng.uniform(-1, 1, (C, FILTERS)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (b, d)
            yy = y[idx]          # (b,)

            # conv forward
            b = x.shape[0]
            pad = KERNEL // 2
            xp = np.pad(x, ((0,0),(pad,pad)), mode='constant')  # (b, d+KERNEL-1)
            # im2col
            col = np.lib.stride_tricks.sliding_window_view(xp, KERNEL, axis=1)  # (b, d, KERNEL)
            conv_out = col @ conv_w.T + conv_b  # (b, d, FILTERS)
            relu_out = np.maximum(conv_out, 0)
            # global max pool over time
            pooled = relu_out.max(axis=1)       # (b, FILTERS)
            # fc
            logits = pooled @ fc_w.T + fc_b     # (b, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = (probs / b).astype(np.float32)  # (b, C)

            # fc grads
            grad_fc_w = grad_logits.T @ pooled + L2 * fc_w
            grad_fc_b = grad_logits.sum(axis=0)
            # backprop through pool (max)
            grad_pooled = grad_logits @ fc_w  # (b, FILTERS)
            grad_relu = np.zeros_like(relu_out)
            max_idx = relu_out.argmax(axis=1)  # (b, FILTERS)
            for i in range(b):
                grad_relu[i, max_idx[i], np.arange(FILTERS)] = grad_pooled[i]
            grad_relu[relu_out <= 0] = 0
            # backprop through conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for i in range(b):
                grad_conv_w += grad_relu[i].T @ col[i]  # (FILTERS, KERNEL)
                grad_conv_b += grad_relu[i].sum(axis=0)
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

    # pack weights
    conv_w, conv_b, fc_w, fc_b = params
    out = struct.pack("<5i", MAGIC, d, C, FILTERS, KERNEL)
    out += mean.astype("<f4").tobytes() + std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int pad = K / 2;
    size_t exp = 20 + (size_t)d * 2 * 4 + (size_t)F * K * 4 + (size_t)F * 4 + (size_t)C * F * 4 + (size_t)C * 4;
    if (nw != (long)exp) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, exp); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *conv_w = ptr; ptr += F * K;
    const float *conv_b = ptr; ptr += F;
    const float *fc_w = ptr; ptr += C * F;
    const float *fc_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_buf = malloc(d * sizeof(float));
    float *conv_out = malloc((d + K - 1) * F * sizeof(float)); // padded conv output per filter
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++)
            in_buf[j] = (xi[j] - mean[j]) / std[j];

        // conv1d with padding='same'
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - pad;
                    if (idx >= 0 && idx < d)
                        sum += in_buf[idx] * w[kk];
                }
                conv_out[f * d + t] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f * d];
            for (int t = 1; t < d; t++) {
                float v = conv_out[f * d + t];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // fc
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++)
                sum += pooled[f] * fc_w[c * F + f];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```