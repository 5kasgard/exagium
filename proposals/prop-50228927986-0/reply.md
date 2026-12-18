```hypothesis
Family: label-cnn1d (1D convolution + global max pooling + linear). 
Why: Anomalies are local (spike, level shift, frequency change) in a 64-step time series. A tiny CNN with 8 filters of kernel 3 captures local motifs; global max pooling gives translation invariance; only ~180 params. 
Failure signal: dev accuracy ≤ label-linear (≈0.90) or inference > 2× label-linear cycles.
```

```python
"""label-cnn1d: 1D CNN (8 filters, kernel 3) + global max-pool + linear for 64-byte ordinal sequences.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)"""
import json, math, struct, sys

import numpy as np

F = 8                 # number of filters
K = 3                 # kernel size
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x434E4E31    # 'CNN1' little-endian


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
    n, d = X.shape
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # per-position z-score normalization (fixed after training)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd           # (n, 64)

    # parameters
    W1 = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)   # (F, 3)
    b1 = np.zeros(F, np.float32)
    W2 = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)   # (F, 2)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # padding for convolution: (n, 64) -> (n, 66) with zeros on both sides
    pad_width = K // 2
    Xp = np.pad(Xn, ((0, 0), (pad_width, pad_width)), mode='constant')   # (n, 66)

    # sliding window view for vectorized convolution: (n, 64, 3)
    from numpy.lib.stride_tricks import sliding_window_view
    patches = sliding_window_view(Xp, K, axis=1)   # (n, 64, 3)

    def softmax_grad(logits, labels):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits, dtype=np.float32)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(labels)), labels] -= 1.0
        return (probs / len(labels)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = patches[idx]          # (B, 64, 3)
            yy = y[idx]
            B = len(yy)

            # forward
            conv = np.einsum('bij,fj->bif', x, W1) + b1      # (B, 64, F)
            relu = np.maximum(conv, 0)
            pool = relu.max(axis=1)                          # (B, F)
            logits = pool @ W2 + b2                          # (B, C)

            # backward
            g = softmax_grad(logits, yy)                     # (B, C)
            gW2 = pool.T @ g + L2 * W2
            gb2 = g.sum(axis=0)
            g_pool = g @ W2.T                                # (B, F)

            # route gradient through max-pooling
            max_idx = relu.argmax(axis=1)                    # (B, F)
            g_relu = np.zeros_like(relu)
            g_relu[np.arange(B)[:, None], max_idx, np.arange(F)] = g_pool

            # ReLU gradient
            g_conv = g_relu * (conv > 0)

            # convolution gradients
            gW1 = np.einsum('bij,bif->fj', x, g_conv) + L2 * W1
            gb1 = g_conv.sum(axis=(0, 1))

            grads = [gW1, gb1, gW2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export weights
    # layout: magic, d, F, K, C; then mu[d], sd[d], W1[F*K], b1[F], W2[F*C], b2[C]  (all float32 LE)
    header = struct.pack("<5i", MAGIC, d, F, K, C)
    body = (mu.tobytes() + sd.tobytes() +
            W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes() +
            W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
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
    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *mu = p; p += d;
    const float *sd = p; p += d;
    const float *W1 = p; p += (long)F * K;
    const float *b1 = p; p += F;
    const float *W2 = p; p += (long)F * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64];
    float conv[64][8];
    float pool[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];

        // convolution with zero padding (K=3, pad=1)
        for (int f = 0; f < F; f++) {
            const float *w = W1 + f * K;
            for (int j = 0; j < d; j++) {
                float sum = b1[f];
                if (j > 0)     sum += xn[j - 1] * w[0];
                sum += xn[j] * w[1];
                if (j + 1 < d) sum += xn[j + 1] * w[2];
                conv[j][f] = sum > 0.0f ? sum : 0.0f;   // ReLU
            }
        }

        // global max pooling
        for (int f = 0; f < F; f++) {
            float m = conv[0][f];
            for (int j = 1; j < d; j++) if (conv[j][f] > m) m = conv[j][f];
            pool[f] = m;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float s = b2[c];
            for (int f = 0; f < F; f++) s += pool[f] * W2[(long)f * C + c];
            scores[c] = s;
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```