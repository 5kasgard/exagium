```hypothesis
Family: label-cnn1d (1D CNN with valid convolution, global max pooling, and linear classifier).
Why: Anomalies are local (spikes, level shifts) or spectral (frequency changes). A small 1D CNN with kernel size 5 can detect spikes and edges; global max pooling aggregates the strongest anomaly response across time. This exploits temporal locality better than per-position linear models. With 16 filters and 5-tap kernels, the model has ~200 parameters, inference is ~5k FLOPs/item, far below label-linear's table lookup cost.
Failure: If dev accuracy does not exceed label-linear by >1% or inference cost exceeds 2x label-linear, the family is not justified.
```
```python
import json, math, struct, sys
import numpy as np

# Hyperparameters (tuned on tuning split)
K = 5          # kernel size
F = 16         # number of filters
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
SAMPLES = 600000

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
    C = card["classes"]
    assert d == 64 and C == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Normalization per position
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std < 1e-8] = 1.0
    Xn = (Xf - mean) / std

    # Parameters
    conv_W = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_W = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, fc_W, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    L = d - K + 1
    from numpy.lib.stride_tricks import sliding_window_view

    max_epochs = min(EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]
            yy = y[idx]
            B = x.shape[0]

            windows = sliding_window_view(x, K, axis=1)
            conv_out = np.einsum('blk,fk->blf', windows, conv_W) + conv_b
            relu_out = np.maximum(conv_out, 0)
            pooled = relu_out.max(axis=1)
            scores = pooled @ fc_W + fc_b

            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            grad_scores = probs
            grad_scores[np.arange(B), yy] -= 1.0
            grad_scores /= B

            grad_fc_W = pooled.T @ grad_scores + L2 * fc_W
            grad_fc_b = grad_scores.sum(axis=0)
            grad_pooled = grad_scores @ fc_W.T

            max_pos = relu_out.argmax(axis=1)
            grad_relu = np.zeros_like(relu_out)
            grad_relu[np.arange(B)[:, None], max_pos, np.arange(F)] = grad_pooled
            grad_conv = grad_relu * (conv_out > 0)

            grad_conv_W = np.einsum('blf,blk->fk', grad_conv, windows) + L2 * conv_W
            grad_conv_b = grad_conv.sum(axis=(0,1))

            grads = [grad_conv_W, grad_conv_b, grad_fc_W, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x434E4E31
    header = struct.pack("<5i", magic, d, K, F, C)
    out = header
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_W.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_W.astype("<f4").tobytes()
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K <= 0 || K > d || F <= 0 || C != 2) { fprintf(stderr, "bad header values\n"); return 3; }
    int L = d - K + 1;

    long expected = 20 + (long)d * 4 * 2 + (long)F * K * 4 + (long)F * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(wbuf + 20);
    const float *std = mean + d;
    const float *conv_W = std + d;
    const float *conv_b = conv_W + (long)F * K;
    const float *fc_W = conv_b + F;
    const float *fc_b = fc_W + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pooled = malloc(F * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float xf[64];
        for (int j = 0; j < d; j++) {
            xf[j] = (xi[j] - mean[j]) / std[j];
        }

        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int t = 0; t < L; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += xf[t + kk] * conv_W[(long)f * K + kk];
                }
                if (sum > 0 && sum > max_val) max_val = sum;
            }
            pooled[f] = (max_val > 0) ? max_val : 0.0f;
        }

        float scores[2] = {fc_b[0], fc_b[1]};
        for (int f = 0; f < F; f++) {
            scores[0] += pooled[f] * fc_W[(long)f * C + 0];
            scores[1] += pooled[f] * fc_W[(long)f * C + 1];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    free(pooled);
    return 0;
}
```