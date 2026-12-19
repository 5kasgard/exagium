```hypothesis
The anomaly types (spike, level shift, frequency change) are local temporal patterns. A 1D convolution with weight sharing (8 filters, kernel size 3) followed by global max‑pooling and a linear classifier captures these patterns more efficiently than a per‑position linear model. It should exceed label‑linear dev accuracy by >0.5% at similar CPU cost. If dev accuracy does not improve by at least 0.5% absolute, the family does not justify its complexity.
```

```python
"""label-conv1d: 1D convolution + global max‑pool + linear classifier for fixed‑size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. Exports weights as:
  int32 magic=0x434F4E56, d, K, F, C
  float32 mean[d], std[d]
  float32 kernel[F*K], bias_conv[F], W_class[F*C], b_class[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
K, F = 3, 8          # kernel size, number of filters (tuned on last 20% of train.in)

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per‑position normalization (like label‑linear)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xn = ((X.astype(np.float32) - mean) / std).astype(np.float32)   # (n, d)

    rng = np.random.default_rng(SEED)
    # He init for conv kernel (input variance ~1 after norm)
    kernel = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    bias_conv = np.zeros(F, np.float32)
    W_class = rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    b_class = np.zeros(C, np.float32)
    params = [kernel, bias_conv, W_class, b_class]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    L = d - K + 1
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B, d)
            yy = y[idx]          # (B,)
            B = x.shape[0]

            # --- forward ---
            # im2col: (B, L, K)
            patches = np.lib.stride_tricks.sliding_window_view(x, K, axis=1)  # (B, L, K)
            conv = np.einsum('blk,fk->blf', patches, kernel) + bias_conv     # (B, L, F)
            relu = np.maximum(conv, 0)
            pool = relu.max(axis=1)                                          # (B, F)
            argmax = relu.argmax(axis=1)                                     # (B, F)
            logits = pool @ W_class + b_class                                # (B, C)
            # softmax + cross‑entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dlogits = probs / B                                              # (B, C)

            # --- backward ---
            dW_class = pool.T @ dlogits + L2 * W_class
            db_class = dlogits.sum(axis=0)
            dpool = dlogits @ W_class.T                                      # (B, F)
            drelu = np.zeros_like(conv)
            drelu[np.arange(B)[:, None], argmax, np.arange(F)] = dpool
            dconv = drelu * (conv > 0)
            dkernel = np.einsum('blf,blk->fk', dconv, patches) + L2 * kernel
            dbias_conv = dconv.sum(axis=(0, 1))

            grads = [dkernel, dbias_conv, dW_class, db_class]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # --- pack weights ---
    out = struct.pack("<5i", 0x434F4E56, d, K, F, C)
    out += mean.tobytes() + std.tobytes()
    out += kernel.astype("<f4").tobytes()
    out += bias_conv.astype("<f4").tobytes()
    out += W_class.astype("<f4").tobytes()
    out += b_class.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * 1D conv (K=3, F=8) + global max‑pool + linear (2 classes). */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 3 || F != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *kernel = std + d;
    const float *bias_conv = kernel + (long)F * K;
    const float *W_class = bias_conv + F;
    const float *b_class = W_class + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);
    float *patch = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) patch[j] = (xi[j] - mean[j]) / std[j]; // reuse patch as normalized input

        // conv + max‑pool
        for (int f = 0; f < F; f++) pool[f] = -INFINITY;
        for (int p = 0; p <= d - K; p++) {
            for (int f = 0; f < F; f++) {
                float sum = bias_conv[f];
                for (int kk = 0; kk < K; kk++)
                    sum += patch[p + kk] * kernel[(long)f * K + kk];
                if (sum > pool[f]) pool[f] = sum;
            }
        }
        // ReLU on pooled values
        for (int f = 0; f < F; f++) if (pool[f] < 0.0f) pool[f] = 0.0f;

        // linear
        for (int c = 0; c < C; c++) logits[c] = b_class[c];
        for (int f = 0; f < F; f++) {
            float v = pool[f];
            for (int c = 0; c < C; c++) logits[c] += v * W_class[(long)f * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```