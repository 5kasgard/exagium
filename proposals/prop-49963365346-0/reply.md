```hypothesis
The anomaly detection task involves identifying injected spikes, level shifts, or frequency changes in 64-sample noisy sinusoids. A 1D convolutional layer with a small kernel can capture local temporal patterns (e.g., a sharp spike or a period change) that a linear model on raw bytes cannot. Global max pooling then provides translation invariance over the window. This lightweight CNN (kernel=5, 16 filters) should exceed label-linear accuracy on dev by >1% while keeping inference cost low. If dev accuracy does not beat label-linear, the hypothesis fails.
```

```python
"""label-conv1d: 1D CNN with one conv layer, ReLU, global max pooling, and linear output.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. Exports weights as:
  int32 magic=0x434F4E31, d=64, K=5, F=16, C=2
  float32 mean[d], std[d]
  float32 conv_w[F][K], conv_b[F]
  float32 dense_w[F][C], dense_b[C]"""
import json, math, struct, sys

import numpy as np

KERNEL_SIZE = 5
NUM_FILTERS = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 200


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
    assert d == 64
    rng = np.random.default_rng(SEED)

    # per-position normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (n, d)

    # model parameters
    # conv: (F, K)
    scale = math.sqrt(2.0 / KERNEL_SIZE)
    conv_w = (rng.normal(0, scale, (NUM_FILTERS, KERNEL_SIZE))).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    # dense: (F, C)
    dense_w = (rng.normal(0, math.sqrt(2.0 / NUM_FILTERS), (NUM_FILTERS, C))).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    K = KERNEL_SIZE
    F = NUM_FILTERS
    out_len = d - K + 1  # 60

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (b, d)
            yy = y[idx]          # (b,)

            # forward
            # conv: (b, out_len, F)
            conv_out = np.zeros((len(idx), out_len, F), np.float32)
            for f in range(F):
                w = conv_w[f]
                b = conv_b[f]
                for t in range(out_len):
                    conv_out[:, t, f] = b + np.dot(x[:, t:t+K], w)
            relu_out = np.maximum(conv_out, 0)
            # global max pooling: (b, F)
            pooled = relu_out.max(axis=1)
            # dense
            logits = pooled @ dense_w + dense_b  # (b, C)
            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = probs / len(yy)  # (b, C)

            # backward dense
            grad_dense_w = pooled.T @ grad_logits + L2 * dense_w
            grad_dense_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ dense_w.T  # (b, F)

            # backward pooling: route gradient to max positions
            grad_relu = np.zeros_like(relu_out)
            for f in range(F):
                max_pos = relu_out[:, :, f].argmax(axis=1)
                for i in range(len(idx)):
                    grad_relu[i, max_pos[i], f] = grad_pooled[i, f]

            # backward ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # backward conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                grad_conv_b[f] = grad_conv[:, :, f].sum(axis=0).sum()
                for t in range(out_len):
                    grad_conv_w[f] += (x[:, t:t+K].T @ grad_conv[:, t, f]).sum(axis=1)
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]

            # Adam update
            t = 0
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                t += 1
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x434F4E31  # "CON1"
    header = struct.pack("<5i", magic, d, K, F, C)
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
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (nw < 20 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 5 || F != 16 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    int out_len = d - K + 1;  // 60
    long expected = 20L + (long)d * 2 * 4 + (long)F * K * 4 + (long)F * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *dense_w = conv_b + F;
    const float *dense_b = dense_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *inorm = malloc(d * sizeof(float));
    float *conv_out = malloc(out_len * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            inorm[j] = (xi[j] - mean[j]) / std[j];
        }

        // convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + (long)f * K;
            float b = conv_b[f];
            for (int t = 0; t < out_len; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    sum += inorm[t + kk] * w[kk];
                }
                conv_out[(long)t * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // global max pooling
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int t = 0; t < out_len; t++) {
                float v = conv_out[(long)t * F + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        // dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * dense_w[(long)f * C + c];
            }
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```