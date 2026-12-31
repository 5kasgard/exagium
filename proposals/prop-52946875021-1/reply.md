```hypothesis
The tinycnn family uses a 1D CNN with 8 filters of kernel size 3, ReLU, global average pooling, and a linear head. It captures local temporal patterns (spikes, frequency shifts) better than per-position linear models while adding only ~700 bytes of weights and ~2k ops/item. If it fails to beat label-linear, the anomalies are either not local or the 4k training windows are too few for even this tiny CNN to generalize.
```
```python
"""tinycnn: 1D CNN (8 filters, kernel 3) + global avg pool + linear for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 50
NUM_FILTERS = 8
KERNEL_SIZE = 3
# Adam
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8

MAGIC = 0x54494E59  # 'YNIT' for tinycnn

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
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Per-position standardization
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std < 1e-8] = 1.0
    Xn = (X.astype(np.float32) - mean) / std   # (n, 64)
    Xn = Xn[:, :, None]                         # (n, 64, 1)

    # Initialize parameters
    # conv_w: (F, K, 1) -> (F, K)
    fan_in = KERNEL_SIZE * 1
    conv_w = (rng.normal(0, math.sqrt(2.0 / fan_in), (NUM_FILTERS, KERNEL_SIZE))).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    # dense_w: (F, C)
    dense_w = (rng.normal(0, math.sqrt(2.0 / (NUM_FILTERS + C)), (NUM_FILTERS, C))).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    out_len = d - KERNEL_SIZE + 1  # 62

    def forward_batch(xb):
        # xb: (b, 64, 1)
        b = xb.shape[0]
        # im2col via as_strided
        from numpy.lib.stride_tricks import as_strided
        stride_b, stride_t, stride_c = xb.strides
        xw = as_strided(xb, shape=(b, out_len, KERNEL_SIZE, 1),
                        strides=(stride_b, stride_t, stride_t, stride_c))
        # conv: (b, out_len, F)
        conv = np.einsum('btki,fk->btf', xw, conv_w) + conv_b
        relu = np.maximum(conv, 0)
        # global avg pool: (b, F)
        pool = relu.mean(axis=1)
        # dense: (b, C)
        logits = pool @ dense_w + dense_b
        return logits, pool, relu, xw

    def loss_grad(logits, yb):
        # logits: (b, C), yb: (b,)
        b = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(b), yb] -= 1.0
        grad_logits = probs / b
        return grad_logits

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, pool, relu, xw = forward_batch(xb)
            g_logits = loss_grad(logits, yb)

            # dense grads
            g_dense_w = pool.T @ g_logits + L2 * dense_w
            g_dense_b = g_logits.sum(axis=0)

            # pool grad
            g_pool = g_logits @ dense_w.T   # (b, F)

            # relu grad (through avg pool)
            g_relu = g_pool[:, None, :] / out_len   # (b, 1, F) broadcast to (b, out_len, F)
            g_relu = g_relu * (relu > 0)            # ReLU mask

            # conv grads
            g_conv_w = np.einsum('btf,btki->fk', g_relu, xw) + L2 * conv_w
            g_conv_b = g_relu.sum(axis=(0,1))

            grads = [g_conv_w, g_conv_b, g_dense_w, g_dense_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Pack weights
    # header: magic, d, C, F, K
    header = struct.pack("<5i", MAGIC, d, C, NUM_FILTERS, KERNEL_SIZE)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        dense_w.astype("<f4").tobytes() +
        dense_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* tinycnn inference: ./infer weights.bin in.rec N
 * 1D CNN: 8 filters, kernel 3, ReLU, global avg pool, linear (2 classes).
 * Weights format: magic(0x54494E59), d, C, F, K; mean[d], std[d], conv_w[F*K], conv_b[F], dense_w[F*C], dense_b[C] (all float32 LE). */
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
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x54494E59) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hdr[1], C = hdr[2], F = hdr[3], K = hdr[4];
    if (d != 64 || C != 2 || F != 8 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int out_len = d - K + 1;  // 62
    size_t expected = 20 + (size_t)d*4*2 + (size_t)F*K*4 + (size_t)F*4 + (size_t)F*C*4 + (size_t)C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 20);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + F * K;
    const float *dense_w = conv_b + F;
    const float *dense_b = dense_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xf[64];
    float conv_out[8][62];
    float pool[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            xf[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < out_len; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    sum += xf[t + kk] * w[kk];
                }
                conv_out[f][t] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // global avg pool
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < out_len; t++) sum += conv_out[f][t];
            pool[f] = sum / out_len;
        }

        // dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) {
                sum += pool[f] * dense_w[f * C + c];
            }
            logits[c] = sum;
        }

        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```