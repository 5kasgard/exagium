```hypothesis
The anomaly types (spike, level shift, frequency change) are local temporal patterns.
A tiny 1D CNN with 8 filters of width 3, ReLU, global max-pooling, and a linear head
captures these patterns better than a linear model on raw bytes, while adding only
~200 multiply-adds per item. If dev accuracy does not exceed label-linear by ≥1%,
the extra complexity is not justified.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score -> conv1d(8 filters, kernel=3, stride=1, no pad) -> ReLU -> global max pool -> linear(2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic 0x434E4E31, d, F, K, C; float32 mean[d], std[d], W_conv[F*K], b_conv[F], W_lin[F*C], b_lin[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F, K = 8, 3          # filters, kernel size
MAGIC = 0x434E4E31   # 'CNN1' little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def im2col(x, kernel):          # x: (N, d) -> (N, d-K+1, K)
    N, d = x.shape
    stride = x.strides[1]
    return np.lib.stride_tricks.as_strided(
        x, shape=(N, d - kernel + 1, kernel), strides=(x.strides[0], stride, stride)
    )


def col2im(col, d):             # col: (N, d-K+1, K) -> (N, d)
    N, L, K = col.shape
    out = np.zeros((N, d), dtype=col.dtype)
    for k in range(K):
        out[:, k:k + L] += col[:, :, k]
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)          # (N, d)

    # He init for conv, Xavier for linear
    W_conv = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    b_conv = np.zeros(F, np.float32)
    W_lin  = (rng.normal(0, math.sqrt(2.0 / F), (C, F)).astype(np.float32))  # (C, F) for easy matmul
    b_lin  = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    Xcol = im2col(Xn, K)                             # (N, L, K), L = d-K+1 = 62

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xcol = Xcol[idx]                          # (B, L, K)
            yy = y[idx]

            # forward
            conv = xcol @ W_conv.T + b_conv           # (B, L, F)
            relu = np.maximum(conv, 0)
            pool = relu.max(axis=1)                   # (B, F)
            logits = pool @ W_lin.T + b_lin           # (B, C)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            dlogits = (probs / len(yy)).astype(np.float32)   # (B, C)

            # backward
            dW_lin = dlogits.T @ pool + L2 * W_lin
            db_lin = dlogits.sum(axis=0)
            dpool = dlogits @ W_lin                     # (B, F)

            drelu = np.zeros_like(relu)
            # scatter max gradient
            max_idx = relu.argmax(axis=1)               # (B, F)
            for b in range(len(yy)):
                for f in range(F):
                    drelu[b, max_idx[b, f], f] = dpool[b, f]

            dconv = drelu * (conv > 0)                  # (B, L, F)
            dW_conv = dconv.transpose(0, 2, 1) @ xcol   # (B, F, K) -> sum over batch
            dW_conv = dW_conv.sum(axis=0) / len(yy) + L2 * W_conv
            db_conv = dconv.sum(axis=(0, 1)) / len(yy)

            dxcol = dconv @ W_conv                      # (B, L, K)
            # dxn not needed (normalization params fixed)

            grads = [dW_conv, db_conv, dW_lin, db_lin]
            t = 1  # we'll use a global step counter
            # Adam update
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # header: magic, d, F, K, C
    hdr = struct.pack("<5i", MAGIC, d, F, K, C)
    body = (mu.astype("<f4").tobytes() +
            sd.astype("<f4").tobytes() +
            W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_lin.astype("<f4").tobytes() +
            b_lin.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(hdr + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (2L * d + (long)F * K + F + (long)C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *mean = p; p += d;
    const float *std  = p; p += d;
    const float *W_conv = p; p += (long)F * K;
    const float *b_conv = p; p += F;
    const float *W_lin  = p; p += (long)C * F;   // stored as (C, F)
    const float *b_lin  = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64], conv[62][8], pool[8], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // conv1d + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K;
            float bf = b_conv[f];
            for (int t = 0; t <= d - K; t++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) sum += xn[t + kk] * wf[kk];
                conv[t][f] = sum > 0 ? sum : 0;
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float mx = conv[0][f];
            for (int t = 1; t <= d - K; t++) if (conv[t][f] > mx) mx = conv[t][f];
            pool[f] = mx;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            const float *wc = W_lin + c * F;
            for (int f = 0; f < F; f++) sum += pool[f] * wc[f];
            logits[c] = sum;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```