```hypothesis
A shallow 1D CNN with 16 filters (kernel 5), ReLU, global max-pooling, and a linear head captures local anomaly patterns (spikes, level shifts) better than a linear model while staying lightweight. The per-position z-scoring preserves the sinusoidal baseline statistics. If dev accuracy does not exceed 0.97, the architecture is insufficient for this task.
```
```python
"""label-cnn1d: 1D CNN with 16 filters (k=5), ReLU, global max-pool, linear head.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
FILTERS, KERNEL = 16, 5
PAD = KERNEL // 2
MAGIC = 0x434E4E31  # 'CNN1'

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
    rng = np.random.default_rng(SEED)

    # per-position z-scoring
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)[:, :, None]  # (N, d, 1)

    # im2col matrix for convolution
    N = Xn.shape[0]
    Xcol = np.lib.stride_tricks.sliding_window_view(
        np.pad(Xn, ((0,0),(PAD,PAD),(0,0)), mode='constant'), KERNEL, axis=1
    ).reshape(N, d, KERNEL)  # (N, d, KERNEL)

    # weights
    W1 = (rng.uniform(-1, 1, (FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    b1 = np.zeros(FILTERS, np.float32)
    W2 = (rng.uniform(-1, 1, (C, FILTERS)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_cross_entropy_grad(logits, yy):
        P = np.exp(logits - logits.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / N))
    for _ in range(epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xcol[idx], y[idx]  # (B, d, K), (B,)
            B = xb.shape[0]

            # forward
            conv = xb @ W1.T + b1                 # (B, d, F)
            h = np.maximum(conv, 0)               # ReLU
            # global max pool
            pool = h.max(axis=1)                  # (B, F)
            argmax = h.argmax(axis=1)             # (B, F)
            logits = pool @ W2.T + b2             # (B, C)

            # backward
            g = softmax_cross_entropy_grad(logits, yb)  # (B, C)
            dW2 = g.T @ pool + L2 * W2
            db2 = g.sum(axis=0)
            dpool = g @ W2                          # (B, F)

            dh = np.zeros_like(h)
            dh[np.arange(B)[:, None], argmax, np.arange(FILTERS)] = dpool
            dconv = dh * (conv > 0)
            dW1 = dconv.transpose(0, 2, 1).reshape(-1, FILTERS).T @ xb.reshape(-1, KERNEL)
            dW1 = (dW1 / B + L2 * W1).astype(np.float32)
            db1 = dconv.mean(axis=(0, 1)).astype(np.float32)

            grads = [dW1, db1, dW2, db2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # export weights
    out = struct.pack("<4i", MAGIC, d, C, FILTERS)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (quantized ordinal). Output: 1 byte class index. */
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
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3];
    if (C != 2 || F != 16 || d != 64) { fprintf(stderr, "unexpected dims\n"); return 3; }
    const int K = 5, PAD = 2;
    long expected = 16L + 4L * (2L * d + (long)F * K + F + (long)C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *mu = p; p += d;
    const float *sd = p; p += d;
    const float *W1 = p; p += (long)F * K;
    const float *b1 = p; p += F;
    const float *W2 = p; p += (long)C * F;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *inpad = malloc((d + 2 * PAD) * sizeof(float));
    float *conv = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* normalize and pad */
        for (int j = 0; j < d; j++) {
            float v = (xi[j] - mu[j]) / sd[j];
            inpad[j + PAD] = v;
        }
        for (int j = 0; j < PAD; j++) inpad[j] = inpad[d + PAD + j] = 0.0f;

        /* convolution + ReLU */
        for (int f = 0; f < F; f++) {
            const float *w = W1 + f * K;
            float bias = b1[f];
            for (int t = 0; t < d; t++) {
                float sum = bias;
                for (int kk = 0; kk < K; kk++) sum += inpad[t + kk] * w[kk];
                conv[t * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        /* global max pool */
        for (int f = 0; f < F; f++) {
            float m = conv[f];
            for (int t = 1; t < d; t++) {
                float v = conv[t * F + f];
                if (v > m) m = v;
            }
            pool[f] = m;
        }

        /* linear layer */
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            const float *w = W2 + c * F;
            for (int f = 0; f < F; f++) sum += pool[f] * w[f];
            logits[c] = sum;
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```