```hypothesis
Family: label-conv1d (1D convolution + global pooling + linear).
Why: The anomaly types (spike, level shift, frequency change) are temporal patterns in a 64-step sequence. A small 1D CNN with a few filters can detect local spikes and gradual shifts better than per-position linear features, while staying extremely cheap (≈50 params, ~2k FLOPs/item). If dev accuracy does not exceed label-linear by ≥0.5 pp, the family is not justified.
```

```python
"""label-conv1d: 1D CNN with global average pooling for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score → Conv1d(1→F, kernel=3, padding=1) → ReLU → GlobalAvgPool → Linear(F→2).
Exports: magic(0x434E5631), d=64, F, K=3, C=2; then float32 arrays:
  mean[d], std[d], W_conv[F][K], b_conv[F], W_fc[C][F], b_fc[C]."""
import json, math, struct, sys
import numpy as np

F = 8          # number of filters
K = 3          # kernel size (odd)
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
PAD = K // 2
MAGIC = 0x434E5631  # 'CNV1' little-endian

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
    C = card["classes"]
    assert C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # per-position normalization
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std                      # (n, d)

    # initialise weights
    W_conv = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    W_fc   = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_fc   = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):                             # x: (B, d)
        # conv1d with padding=1, stride=1 → (B, d, F)
        B = x.shape[0]
        x_pad = np.pad(x, ((0,0),(PAD,PAD)), mode='constant')   # (B, d+2)
        # im2col
        cols = np.lib.stride_tricks.sliding_window_view(x_pad, K, axis=1)  # (B, d, K)
        h = np.einsum('bdk,fk->bdf', cols, W_conv) + b_conv      # (B, d, F)
        h = np.maximum(h, 0)                                     # ReLU
        h = h.mean(axis=1)                                       # global avg pool → (B, F)
        logits = h @ W_fc.T + b_fc                               # (B, C)
        return logits, h

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        prob = exp / exp.sum(axis=1, keepdims=True)
        prob[np.arange(len(yy)), yy] -= 1.0
        return (prob / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = Xn[idx].astype(np.float32)
            yb = y[idx]
            logits, h = forward(xb)
            g = softmax_grad(logits, yb)                 # (B, C)

            # gradients
            g_fc = g.T @ h + L2 * W_fc                   # (C, F)
            b_fc_g = g.sum(axis=0)                       # (C,)

            # backprop through pool (average)
            g_h = g @ W_fc                               # (B, F)
            g_h = g_h / d                                # (B, F)  each position gets 1/d

            # backprop through ReLU
            g_h = g_h * (h > 0)                          # but h is post-pool; need pre-pool activations
            # Recompute pre-pool activations for this batch
            xb_pad = np.pad(xb, ((0,0),(PAD,PAD)), mode='constant')
            cols = np.lib.stride_tricks.sliding_window_view(xb_pad, K, axis=1)
            pre = np.einsum('bdk,fk->bdf', cols, W_conv) + b_conv  # (B, d, F)
            g_h = g_h[:, None, :] * (pre > 0)            # (B, d, F)

            # conv gradients
            g_conv = np.einsum('bdk,bdf->fk', cols, g_h) + L2 * W_conv   # (F, K)
            b_conv_g = g_h.sum(axis=(0,1))                             # (F,)

            grads = [g_conv, b_conv_g, g_fc, b_fc_g]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    out = struct.pack("<5i", MAGIC, d, F, K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights layout (little-endian):
 *   int32 magic(0x434E5631), d, F, K, C
 *   float32 mean[d], std[d]
 *   float32 W_conv[F][K], b_conv[F]
 *   float32 W_fc[C][F], b_fc[C] */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int PAD = K/2;
    long expected = 20L + 4L*(d + d + F*K + F + C*F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * F);          // pooled features
    float *logits = malloc(sizeof(float) * C);
    float *conv_out = malloc(sizeof(float) * d * F); // pre-pool activations

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        float xn[64];
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // conv1d + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = W_conv + (long)f * K;
            float b = b_conv[f];
            for (int j = 0; j < d; j++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - PAD;
                    float val = (idx >= 0 && idx < d) ? xn[idx] : 0.0f;
                    sum += val * w[kk];
                }
                conv_out[(long)j * F + f] = sum > 0 ? sum : 0;
            }
        }

        // global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int j = 0; j < d; j++) sum += conv_out[(long)j * F + f];
            h[f] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += h[f] * W_fc[(long)c * F + f];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```