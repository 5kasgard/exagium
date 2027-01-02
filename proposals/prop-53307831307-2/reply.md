```hypothesis
Family: label-cnn1d (1D convolutional network with global max pooling).
Why: The anomaly types (spike, level shift, frequency change) are local or global temporal patterns.
A small 1D CNN with weight sharing across the 64 time steps can detect these patterns more efficiently
than a per-position linear model. Global max pooling aggregates the most anomalous response.
The model has ~66 parameters (conv: 5×8, linear: 8×2) so it trains fast and infers with minimal CPU.
Failure signal: dev accuracy ≤ label-linear (≈0.90) or inference cost > 2× label-linear.
```

```python
"""label-cnn1d: 1D CNN with global max pooling for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: input 64×1 -> Conv1D(kernel=5, filters=8, padding=same) -> ReLU
-> GlobalMaxPool -> Linear(8->2) -> logits.
Weights format (little-endian):
  magic(0x434E4E31), d, K, F, C, mean, std,
  conv_w[K*F], conv_b[F], lin_w[F*C], lin_b[C]  (all float32)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 64, 50
K, F, C = 5, 8, 2  # kernel, filters, classes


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
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # convert bytes to float [-1,1] then standardize globally
    Xf = (X.astype(np.float32) - 127.5) / 127.5
    mean = Xf.mean()
    std = Xf.std() or 1.0
    Xn = (Xf - mean) / std  # (n, d)

    rng = np.random.default_rng(SEED)
    # He init for conv (ReLU), Xavier for linear
    conv_w = rng.normal(0, math.sqrt(2.0 / K), (K, F)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # im2col indices for padding same (K=5 -> pad 2 each side)
    pad = K // 2
    col_idx = np.arange(K)[:, None] + np.arange(d)[None, :]  # (K, d)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (b, d)
            yy = y[idx]          # (b,)
            b = x.shape[0]

            # forward
            x_pad = np.pad(x, ((0, 0), (pad, pad)), mode="constant")  # (b, d+4)
            cols = x_pad[:, col_idx]  # (b, K, d)
            conv = np.einsum("bkd,kf->bfd", cols, conv_w) + conv_b  # (b, d, F)
            h = np.maximum(conv, 0)                               # ReLU
            pool = h.max(axis=1)                                  # (b, F)
            logits = pool @ lin_w + lin_b                         # (b, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b  # (b, C)

            # backward
            grad_lin_w = pool.T @ grad_logits + L2 * lin_w
            grad_lin_b = grad_logits.sum(0)
            grad_pool = grad_logits @ lin_w.T                      # (b, F)

            # max pooling gradient: route to argmax positions
            grad_h = np.zeros_like(h)
            argmax = h.argmax(axis=1)  # (b, F)
            for i in range(b):
                grad_h[i, argmax[i], np.arange(F)] = grad_pool[i]
            grad_conv = grad_h * (conv > 0)  # ReLU derivative

            # conv gradient wrt weights and input (not needed for input)
            grad_conv_w = np.einsum("bkd,bfd->kf", cols, grad_conv) + L2 * conv_w
            grad_conv_b = grad_conv.sum(axis=(0, 1))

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
    out = struct.pack("<5iff", magic, d, K, F, C, mean, std)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0/1). */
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
    float *fp = (float *)wb;
    if (nw < 7*4 || *(uint32_t *)wb != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = ((int32_t *)wb)[1], K = ((int32_t *)wb)[2], F = ((int32_t *)wb)[3], C = ((int32_t *)wb)[4];
    float mean = fp[5], std = fp[6];
    float *conv_w = fp + 7;
    float *conv_b = conv_w + K * F;
    float *lin_w = conv_b + F;
    float *lin_b = lin_w + F * C;
    size_t expected = 7*4 + (K*F + F + F*C + C)*4;
    if (nw != (long)expected || C != 2 || d != 64) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *inp = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize input
        for (int j = 0; j < d; j++)
            inp[j] = ((xi[j] - 127.5f) / 127.5f - mean) / std;

        // conv1d padding same (K=5, pad=2)
        int pad = K / 2;
        for (int f = 0; f < F; f++) {
            for (int j = 0; j < d; j++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - pad;
                    if (idx >= 0 && idx < d)
                        sum += inp[idx] * conv_w[kk * F + f];
                }
                conv_out[j * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global max pooling
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f];
            for (int j = 1; j < d; j++)
                if (conv_out[j * F + f] > mx) mx = conv_out[j * F + f];
            pool[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++)
                sum += pool[f] * lin_w[f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```