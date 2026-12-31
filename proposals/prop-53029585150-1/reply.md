```hypothesis
Family: label-cnn1d (1D convolutional net with global average pooling).
Why: The anomaly types (spike, level shift, frequency change) are local or global temporal patterns. A small 1D CNN with kernel size 3 captures local derivatives and frequency cues, while global average pooling aggregates them into a fixed-size representation. This exploits the time-series structure that label-linear ignores, yet has only ~150 parameters (8 filters × 3 + 8 + 8×2 + 2) so it trains fast and infers with ~1k FLOPs/item.
Failure signal: If dev accuracy ≤ label-linear (≈90% on this task) or inference cost > 2× label-linear, the family does not justify its complexity.
```

```python
"""label-cnn1d: 1D CNN with global average pooling for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: input 64 → per-window z-score → Conv1D(8 filters, kernel=3, pad=1) → ReLU
→ GlobalAvgPool → Dense(2) → softmax. Trained with Adam (lr=1e-3, L2=1e-4)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2 = 1e-3, 1e-4
BATCH, EPOCHS = 64, 80
F, K, C = 8, 3, 2          # filters, kernel size, classes
PAD = K // 2                # =1 for 'same' padding
MAGIC = 0x314E4E43          # 'CNN1' little-endian


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == 64 and card["classes"] == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-window z-score normalization (fixed preprocessing, no backprop)
    Xf = X.astype(np.float32)
    mu = Xf.mean(axis=1, keepdims=True)
    sd = Xf.std(axis=1, keepdims=True) + 1e-8
    Xn = (Xf - mu) / sd                     # (n, 64)

    # sliding windows for convolution: (n, 64, 3)
    from numpy.lib.stride_tricks import sliding_window_view
    Xpad = np.pad(Xn, ((0, 0), (PAD, PAD)), mode='constant')
    windows = sliding_window_view(Xpad, K, axis=1)   # (n, 64, 3)

    rng = np.random.default_rng(SEED)
    # He init for conv (ReLU), Xavier for dense
    Wc = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    bc = np.zeros(F, np.float32)
    Wd = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    bd = np.zeros(C, np.float32)
    params = [Wc, bc, Wd, bd]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            win = windows[idx]               # (b, 64, 3)
            yy = y[idx]
            b = len(yy)

            # forward
            conv = np.einsum('bjk,fk->bjf', win, Wc) + bc   # (b, 64, F)
            relu = np.maximum(conv, 0)
            pool = relu.mean(axis=1)                         # (b, F)
            logits = pool @ Wd + bd                          # (b, C)
            # stable softmax
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs = exp / exp.sum(axis=1, keepdims=True)
            # loss gradient
            grad_logits = probs.copy()
            grad_logits[np.arange(b), yy] -= 1.0
            grad_logits /= b

            # backward
            grad_Wd = pool.T @ grad_logits                    # (F, C)
            grad_bd = grad_logits.sum(axis=0)                 # (C,)
            grad_pool = grad_logits @ Wd.T                    # (b, F)

            grad_relu = (grad_pool[:, None, :] / 64) * (conv > 0)   # (b, 64, F)
            grad_bc = grad_relu.sum(axis=(0, 1))                       # (F,)
            grad_Wc = np.einsum('bjk,bjf->fk', win, grad_relu)         # (F, K)

            grads = [grad_Wc, grad_bc, grad_Wd, grad_bd]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * (m_hat / (np.sqrt(v_hat) + eps) + L2 * p)

    # pack weights: magic, d=64, F, K, C; then Wc(F*K), bc(F), Wd(F*C), bd(C) all float32 LE
    header = struct.pack("<5i", MAGIC, 64, F, K, C)
    body = (Wc.astype("<f4").tobytes() + bc.astype("<f4").tobytes() +
            Wd.astype("<f4").tobytes() + bd.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    if (nw < 20 || hd[0] != 0x314E4E43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || K != 3 || F != 8 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 + 4L * (F * K + F + F * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *Wc = (const float *)(hd + 5);
    const float *bc = Wc + F * K;
    const float *Wd = bc + F;
    const float *bd = Wd + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_f[64], win[64][3], conv[64][8], pool[8], logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // per-window z-score
        float sum = 0.0f, sq = 0.0f;
        for (int j = 0; j < 64; j++) {
            in_f[j] = (float)xi[j];
            sum += in_f[j];
        }
        float mu = sum / 64.0f;
        for (int j = 0; j < 64; j++) {
            float d = in_f[j] - mu;
            sq += d * d;
            in_f[j] = d;
        }
        float sd = sqrtf(sq / 64.0f + 1e-8f);
        for (int j = 0; j < 64; j++) in_f[j] /= sd;

        // convolution with zero padding (pad=1)
        for (int f = 0; f < F; f++) {
            pool[f] = 0.0f;
        }
        for (int p = 0; p < 64; p++) {
            for (int f = 0; f < F; f++) {
                float acc = bc[f];
                for (int kk = 0; kk < 3; kk++) {
                    int idx = p + kk - 1;
                    if (idx >= 0 && idx < 64) acc += in_f[idx] * Wc[f * 3 + kk];
                }
                float relu = acc > 0.0f ? acc : 0.0f;
                pool[f] += relu;
            }
        }
        for (int f = 0; f < F; f++) pool[f] /= 64.0f;

        // dense layer
        logits[0] = bd[0]; logits[1] = bd[1];
        for (int f = 0; f < F; f++) {
            logits[0] += pool[f] * Wd[f * 2 + 0];
            logits[1] += pool[f] * Wd[f * 2 + 1];
        }
        out_byte = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```