```hypothesis
A tiny 1D CNN (8 filters, kernel 3, global average pooling, linear head) exploits local temporal structure of the 64-sample sinusoids. Spikes, level shifts, and frequency changes produce distinct local patterns that a linear per-position model cannot capture. The model adds only ~200 float32 weights and ~2k FLOPs/item. If dev accuracy does not beat label-linear by ≥1 pp, the anomalies lack consistent local signatures or the capacity is still too low.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences (anomaly task).
train.py: deterministic numpy training, exports compact weights for infer.c.
Architecture: per-position z-score → Conv1D(8 filters, kernel=3, pad=1) → ReLU →
GlobalAvgPool → Linear(2) → logits. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
NUM_FILTERS, KERNEL = 8, 3
MAGIC = 0x434E4E31  # 'CNN1'


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, kernel):          # x: (B, D) → (B, D, kernel)
    B, D = x.shape
    pad = kernel // 2
    xp = np.pad(x, ((0, 0), (pad, pad)), mode='constant')
    cols = np.lib.stride_tricks.sliding_window_view(xp, kernel, axis=1)
    return cols                  # (B, D, kernel)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    D = X.shape[1]
    assert D == 64 and C == 2 and NUM_FILTERS > 0 and KERNEL == 3

    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)          # (N, D)

    # parameters
    # conv_w: (F, K), conv_b: (F,)
    # fc_w:   (F, C), fc_b:   (C,)
    conv_w = (rng.normal(0, math.sqrt(2.0 / KERNEL), (NUM_FILTERS, KERNEL))).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    fc_w   = (rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C))).astype(np.float32)
    fc_b   = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    N = Xn.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / N))
    t = 0

    for _ in range(max_epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]                       # (B, D)
            yy = y[idx]

            # forward
            cols = im2col(x, KERNEL)          # (B, D, K)
            conv_out = cols @ conv_w.T + conv_b  # (B, D, F)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=1)      # (B, F)
            logits = pool_out @ fc_w + fc_b       # (B, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)   # (B, C)

            # backward
            grad_fc_w = pool_out.T @ grad_logits + L2 * fc_w      # (F, C)
            grad_fc_b = grad_logits.sum(axis=0)                   # (C,)
            grad_pool = grad_logits @ fc_w.T                      # (B, F)

            grad_relu = grad_pool[:, None, :] / D                 # (B, 1, F) broadcast to (B, D, F)
            grad_relu[relu_out == 0] = 0.0

            grad_conv_w = np.einsum('bdk, bdf -> fk', cols, grad_relu) + L2 * conv_w  # (F, K)
            grad_conv_b = grad_relu.sum(axis=(0, 1))                                    # (F,)

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, D, C, F, K; mu[D], sd[D]; conv_w[F][K], conv_b[F]; fc_w[F][C], fc_b[C]
    header = struct.pack("<5i", MAGIC, D, C, NUM_FILTERS, KERNEL)
    body = (mu.tobytes() + sd.tobytes() +
            conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer.c: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights layout (little-endian):
 *   int32 magic(0x434E4E31), D, C, F, K
 *   float mu[D], sd[D]
 *   float conv_w[F][K], conv_b[F]
 *   float fc_w[F][C], fc_b[C] */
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
    int D = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (D != 64 || C != 2 || F != 8 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }

    long expected = 20L + (long)D * 2 * 4 + (long)F * K * 4 + (long)F * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + D;
    const float *conv_w = sd + D;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * D);
    float *conv_out = malloc(sizeof(float) * D * F);
    float *pool_out = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }

        /* normalize */
        for (int j = 0; j < D; j++)
            norm[j] = (xi[j] - mu[j]) / sd[j];

        /* conv1d with padding=1 (kernel=3) */
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int j = 0; j < D; j++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - 1;                 // K=3 → offsets -1,0,1
                    if (idx >= 0 && idx < D)
                        sum += norm[idx] * w[kk];
                }
                conv_out[j * F + f] = sum > 0 ? sum : 0;  // ReLU
            }
        }

        /* global average pooling */
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int j = 0; j < D; j++) sum += conv_out[j * F + f];
            pool_out[f] = sum / D;
        }

        /* linear head */
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        /* argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```