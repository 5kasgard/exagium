```hypothesis
A tiny 1D CNN (8 filters, kernel 3) on per-position z-scored bytes with global max-pooling and a 2-class linear head
exploits translation-invariant local patterns (spike, level shift, frequency change) better than a linear model.
Inference cost is ~2.6k FLOPs/item (vs ~1k for linear), still microsecond-scale. Failure would show linear is already optimal
for this 10%-anomaly regime or that positional information is crucial (CNN is shift-equivariant).
```

```python
import json, math, struct, sys
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SEED, LR, L2, BATCH, EPOCHS = 1, 3e-3, 1e-4, 64, 20
F, K = 8, 3          # filters, kernel size
PAD = K // 2
C = 2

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-position z-score statistics
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)          # (n, d)

    rng = np.random.default_rng(SEED)
    # He init for ReLU
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w  = (rng.normal(0, math.sqrt(2.0 / F), (C, F))).astype(np.float32)
    lin_b  = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(z):       # z: (B, d)
        zp = np.pad(z, ((0,0),(PAD,PAD)), mode='constant')          # (B, d+2)
        win = sliding_window_view(zp, K, axis=1)                    # (B, d, K)
        conv = np.einsum('bdk,fk->bdf', win, conv_w) + conv_b       # (B, d, F)
        relu = np.maximum(conv, 0)
        pool = relu.max(axis=1)                                     # (B, F)
        logits = pool @ lin_w.T + lin_b                             # (B, C)
        return logits, pool, relu, conv, win

    def loss_grad(logits, yy):
        # softmax cross-entropy gradient dL/dlogits
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Z[idx], y[idx]
            logits, pool, relu, conv, win = forward(z)
            g_logits = loss_grad(logits, yy)                        # (B, C)

            # linear gradients
            g_lin_w = g_logits.T @ pool + L2 * lin_w
            g_lin_b = g_logits.sum(axis=0)
            g_pool  = g_logits @ lin_w                              # (B, F)

            # max-pool gradient: route to argmax positions
            g_relu = np.zeros_like(relu)
            argmax = relu.argmax(axis=1)                            # (B, F)
            for b in range(len(yy)):
                for f in range(F):
                    g_relu[b, argmax[b, f], f] = g_pool[b, f]

            # ReLU gradient
            g_conv = g_relu * (conv > 0)

            # convolution gradients
            g_conv_w = np.einsum('bdf,bdk->fk', g_conv, win) + L2 * conv_w
            g_conv_b = g_conv.sum(axis=(0,1))

            grads = [g_conv_w, g_conv_b, g_lin_w, g_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, K, F, C; then mu[d], sd[d], conv_w[F*K], conv_b[F], lin_w[C*F], lin_b[C]
    magic = 0x434E4E31  # 'CNN1'
    hdr = struct.pack("<5i", magic, d, K, F, C)
    body = (mu.astype("<f4").tobytes() +
            sd.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(hdr + body)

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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    int PAD = K / 2;
    if (d != 64 || C != 2 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t exp = 20 + 4L * (2L*d + (long)F*K + F + (long)C*F + C);
    if (nw != exp) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, exp); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *conv_w = sd + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *lin_w  = conv_b + F;
    const float *lin_b  = lin_w  + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *in_buf = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* standardize */
        for (int j = 0; j < d; j++) in_buf[j] = (xi[j] - mu[j]) / sd[j];

        /* conv + ReLU */
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - PAD;
                    if (idx >= 0 && idx < d) acc += in_buf[idx] * conv_w[f * K + kk];
                }
                conv_out[t * F + f] = acc > 0 ? acc : 0;
            }
        }

        /* global max-pool */
        for (int f = 0; f < F; f++) {
            float m = conv_out[f];
            for (int t = 1; t < d; t++) {
                float v = conv_out[t * F + f];
                if (v > m) m = v;
            }
            pool[f] = m;
        }

        /* linear */
        for (int c = 0; c < C; c++) {
            float s = lin_b[c];
            for (int f = 0; f < F; f++) s += pool[f] * lin_w[c * F + f];
            scores[c] = s;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```