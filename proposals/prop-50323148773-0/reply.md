```hypothesis
Family: label-cnn1d (1D convolutional network). 
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) in 64-sample sequences. A small 1D CNN with 8 filters of kernel size 3 can detect these motifs, followed by global average pooling and a linear classifier. This adds minimal parameters (≈200) and inference cost (≈1.5k FLOPs) while capturing translation-invariant features that a linear model misses. 
Failure signal: Dev accuracy ≤ label-linear or instructions/item > 2× label-linear.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-byte z-score normalization -> Conv1d(1->8, kernel=3, padding=1) -> ReLU -> GlobalAvgPool -> Linear(8->2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic seed=1.
Weights format: magic=0x434E4E31, int32[d, F, K, C], then float32 mean[d], std[d], conv_w[F*K], conv_b[F], lin_w[F*C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F, K = 8, 3  # filters, kernel size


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
    assert d == 64 and C == 2 and all(t == "ordinal" for t in card["input"]["types"])

    rng = np.random.default_rng(SEED)
    # per-byte z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd  # (n, d)

    # init weights
    conv_w = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w = rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    def forward(x):  # x: (b, d)
        # conv: (b, F, d) with padding=1
        b = x.shape[0]
        x_pad = np.pad(x, ((0, 0), (1, 1)), mode='constant')  # (b, d+2)
        # im2col: (b, d, K) -> (b*d, K)
        col = np.lib.stride_tricks.sliding_window_view(x_pad, K, axis=1)  # (b, d, K)
        col = col.reshape(-1, K)
        out = col @ conv_w.T + conv_b  # (b*d, F)
        out = out.reshape(b, d, F).transpose(0, 2, 1)  # (b, F, d)
        out = np.maximum(out, 0)  # ReLU
        # global avg pool
        pooled = out.mean(axis=2)  # (b, F)
        logits = pooled @ lin_w + lin_b  # (b, C)
        return logits, out, pooled, col

    def softmax_cross_entropy(logits, y):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
        grad = probs
        grad[np.arange(len(y)), y] -= 1.0
        grad /= len(y)
        return loss, grad

    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, conv_out, pooled, col = forward(xb)
            loss, grad_logits = softmax_cross_entropy(logits, yb)

            # backward
            # lin_w, lin_b
            grad_lin_w = pooled.T @ grad_logits + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ lin_w.T  # (b, F)

            # pool -> conv_out (b, F, d)
            grad_conv_out = grad_pooled[:, :, None] / d  # (b, F, d)
            # ReLU
            grad_conv_out *= (conv_out > 0)
            # transpose to (b, d, F)
            grad_conv_out = grad_conv_out.transpose(0, 2, 1).reshape(-1, F)  # (b*d, F)

            # conv_w, conv_b
            grad_conv_b = grad_conv_out.sum(axis=0)
            grad_conv_w = grad_conv_out.T @ col + L2 * conv_w  # (F, K)

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434E4E31  # "CNN1"
    hdr = struct.pack("<5i", magic, d, F, K, C)
    blob = (mu.tobytes() + sd.tobytes() +
            conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() + lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(hdr + blob)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "bad architecture params\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *col = malloc(sizeof(float) * K);          // K=3
    float *conv_out = malloc(sizeof(float) * F * d); // F*d
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize and compute convolution with padding=1
        // We'll compute output for each filter and each position t=0..d-1
        for (int f = 0; f < F; f++) {
            float sum_pool = 0.0f;
            for (int t = 0; t < d; t++) {
                float acc = conv_b[f];
                // kernel indices: t-1, t, t+1
                for (int kk = 0; kk < K; kk++) {
                    int idx = t - 1 + kk;
                    float val = 0.0f;
                    if (idx >= 0 && idx < d) {
                        val = (xi[idx] - mu[idx]) / sd[idx];
                    }
                    acc += val * conv_w[(long)f * K + kk];
                }
                float relu = acc > 0.0f ? acc : 0.0f;
                conv_out[(long)f * d + t] = relu;
                sum_pool += relu;
            }
            pooled[f] = sum_pool / d;
        }

        // linear layer
        for (int c = 0; c < C; c++) {
            float acc = lin_b[c];
            for (int f = 0; f < F; f++) {
                acc += pooled[f] * lin_w[(long)f * C + c];
            }
            logits[c] = acc;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```