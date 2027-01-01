```hypothesis
Family: label-tinyconv – a 1D convolutional network with 8 filters of kernel size 3, global average pooling, and a linear head.
Why: The anomalies (spikes, level shifts, frequency changes) are local temporal patterns that convolutions capture naturally. With only ~180 parameters and ~500 multiply-adds per window, it adds negligible cost over label-linear while modeling position-invariant features.
Failure: If dev accuracy does not exceed label-linear by ≥0.5% absolute, the extra complexity is not justified.
```

```python
"""label-tinyconv: 1D conv (8 filters, kernel 3, padding=1) + global avg pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  uint32 magic=0x54434E31 ('TCN1'), int32 d, C, F, K
  float32 pos_mean[d], pos_std[d]
  float32 conv_w[F*K], conv_b[F]
  float32 fc_w[F*C], fc_b[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
F = 8          # number of filters
K = 3          # kernel size
PAD = 1        # padding = (K-1)//2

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
    assert d == 64 and C == 2 and K == 3 and PAD == 1

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-position normalization stats on full training set
    rng = np.random.default_rng(SEED)
    Xf = X.astype(np.float64)
    pos_mean = Xf.mean(axis=0)
    pos_std = Xf.std(axis=0)
    pos_std[pos_std == 0] = 1.0
    Xn = (Xf - pos_mean) / pos_std   # (n, d)

    # He init for conv (ReLU), Xavier for fc
    conv_w = (rng.normal(0, math.sqrt(2.0 / (K * 1)), (K, F))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / (F + C)), (F, C))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # pre-pad normalized data once (padding with 0 = mean)
    Xp = np.pad(Xn.astype(np.float32), ((0,0), (PAD, PAD)), mode='constant')  # (n, d+2)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = Xp[idx]          # (B, d+2)
            yb = y[idx]
            B = len(idx)

            # im2col: (B, d, K)
            col = np.lib.stride_tricks.sliding_window_view(xb, K, axis=1)  # (B, d, K)
            # conv: (B, d, K) @ (K, F) -> (B, d, F)
            conv_out = col @ conv_w + conv_b
            h = np.maximum(conv_out, 0)      # ReLU
            # global average pooling over d positions
            pooled = h.mean(axis=1)          # (B, F)
            # linear
            logits = pooled @ fc_w + fc_b    # (B, C)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B

            # backward
            # fc gradients
            g_fc_w = pooled.T @ probs + L2 * fc_w
            g_fc_b = probs.sum(axis=0)
            # pooled gradient
            g_pooled = probs @ fc_w.T
            # h gradient (before pooling)
            g_h = g_pooled[:, None, :] / d   # (B, 1, F) broadcast to (B, d, F)
            # ReLU mask
            g_h *= (conv_out > 0)
            # conv gradients
            g_conv_w = col.transpose(0,2,1) @ g_h  # (B, K, F) summed over B
            g_conv_w = g_conv_w.sum(axis=0) + L2 * conv_w
            g_conv_b = g_h.sum(axis=(0,1))

            grads = [g_conv_w.astype(np.float32), g_conv_b.astype(np.float32),
                     g_fc_w.astype(np.float32), g_fc_b.astype(np.float32)]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x54434E31  # 'TCN1'
    header = struct.pack("<5i", magic, d, C, F, K)
    body = (pos_mean.astype("<f4").tobytes() +
            pos_std.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-tinyconv infer: ./infer weights.bin in.rec N
 * 1D conv (F filters, kernel K=3, padding=1) + global avg pool + linear.
 * Weights layout (little-endian):
 *   uint32 magic=0x54434E31, int32 d, C, F, K
 *   float32 pos_mean[d], pos_std[d]
 *   float32 conv_w[F*K], conv_b[F]
 *   float32 fc_w[F*C], fc_b[C] */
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
    if (hd[0] != 0x54434E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    const float *ptr = (const float *)(hd + 5);
    const float *pos_mean = ptr; ptr += d;
    const float *pos_std  = ptr; ptr += d;
    const float *conv_w   = ptr; ptr += F * K;
    const float *conv_b   = ptr; ptr += F;
    const float *fc_w     = ptr; ptr += F * C;
    const float *fc_b     = ptr; ptr += C;
    long expected = 20 + 4L * (2*d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float norm[64];
    float pooled[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - pos_mean[j]) / pos_std[j];
        }

        // conv + ReLU, accumulate for global average pooling
        for (int f = 0; f < F; f++) pooled[f] = 0.0f;
        for (int j = 0; j < d; j++) {
            // indices j-1, j, j+1 with zero padding
            float w0 = (j > 0) ? norm[j-1] : 0.0f;
            float w1 = norm[j];
            float w2 = (j+1 < d) ? norm[j+1] : 0.0f;
            for (int f = 0; f < F; f++) {
                const float *kw = conv_w + f * K;
                float val = w0 * kw[0] + w1 * kw[1] + w2 * kw[2] + conv_b[f];
                if (val > 0) pooled[f] += val;
            }
        }
        for (int f = 0; f < F; f++) pooled[f] /= d;

        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * fc_w[f * C + c];
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```