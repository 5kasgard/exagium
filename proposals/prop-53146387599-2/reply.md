```hypothesis
Propose "tinycnn": shared byte embedding (8-d) -> 1D conv (16 filters, kernel 3, ReLU) -> global average pool -> linear (2 classes). Captures local temporal anomalies (spikes, level shifts, frequency changes) better than linear models. ~25k ops/item. Fails if dev accuracy ≤ 0.988.
```

```python
import json, math, struct, sys

import numpy as np

# hyperparameters
E = 8          # embedding dimension
F = 16         # number of conv filters
K = 3          # kernel size
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kernel_size):
    # x: (B, L, E) -> (B, L, kernel_size, E) with zero padding
    B, L, E = x.shape
    pad = kernel_size // 2
    x_pad = np.pad(x, ((0,0),(pad,pad),(0,0)), mode='constant')
    # stride_tricks for sliding window
    from numpy.lib.stride_tricks import as_strided
    shape = (B, L, kernel_size, E)
    strides = (x_pad.strides[0], x_pad.strides[1], x_pad.strides[1], x_pad.strides[2])
    return as_strided(x_pad, shape=shape, strides=strides).reshape(B * L, kernel_size * E)

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]  # 64
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # He initialization for ReLU
    emb = (rng.normal(0, math.sqrt(2.0 / 256), (256, E))).astype(np.float32)
    conv_w = (rng.normal(0, math.sqrt(2.0 / (K * E)), (F, K * E))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / F), (C, F))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_bytes[idx]          # (B, d)
            yb = y[idx]                # (B,)
            B = len(idx)

            # forward
            x_emb = emb[xb]            # (B, d, E)
            windows = im2col(x_emb, K) # (B*d, K*E)
            conv_out = windows @ conv_w.T + conv_b  # (B*d, F)
            relu = np.maximum(conv_out, 0)
            pool = relu.reshape(B, d, F).mean(axis=1)  # (B, F)
            logits = pool @ fc_w.T + fc_b              # (B, C)

            # softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = (probs / B).astype(np.float32)   # (B, C)

            # backward
            # fc
            dfc_w = dlogits.T @ pool + L2 * fc_w
            dfc_b = dlogits.sum(axis=0)
            dpool = dlogits @ fc_w                       # (B, F)

            # pool -> relu
            drelu = np.repeat(dpool[:, None, :] / d, d, axis=1).reshape(B * d, F)  # (B*d, F)
            drelu[conv_out <= 0] = 0

            # conv
            dconv_w = drelu.T @ windows + L2 * conv_w
            dconv_b = drelu.sum(axis=0)
            dwindows = drelu @ conv_w                    # (B*d, K*E)

            # embedding
            dwindows_4d = dwindows.reshape(B, d, K, E)
            # accumulate gradients into padded embedding gradient
            pad = K // 2
            demb_pad = np.zeros((B, d + 2*pad, E), dtype=np.float32)
            for k in range(K):
                demb_pad[:, k:k+d, :] += dwindows_4d[:, :, k, :]
            demb = demb_pad[:, pad:pad+d, :]  # (B, d, E)

            # scatter-add to embedding matrix
            demb_total = np.zeros_like(emb)
            np.add.at(demb_total, xb.ravel(), demb.reshape(-1, E))

            grads = [demb_total, dconv_w, dconv_b, dfc_w, dfc_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, E, F, K, C (6 int32)
    magic = 0x54494E59  # "YNIT" for tinycnn
    header = struct.pack("<6i", magic, d, E, F, K, C)
    body = (emb.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x54494E59) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (C < 1 || C > 256 || K != 3) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 24
        + 4L * 256 * E
        + 4L * F * K * E
        + 4L * F
        + 4L * C * F
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256L * E;
    const float *conv_b = conv_w + (long)F * K * E;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // buffers
    float *x_emb = malloc(sizeof(float) * d * E);
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embedding lookup
        for (int p = 0; p < d; p++) {
            const float *e = emb + (long)xi[p] * E;
            float *dst = x_emb + (long)p * E;
            for (int j = 0; j < E; j++) dst[j] = e[j];
        }

        // conv1d with padding=1, kernel=3
        for (int p = 0; p < d; p++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < 3; kk++) {
                    int src_p = p + kk - 1;
                    if (src_p >= 0 && src_p < d) {
                        const float *w = conv_w + ((long)f * K * E) + kk * E;
                        const float *inp = x_emb + (long)src_p * E;
                        for (int j = 0; j < E; j++) sum += inp[j] * w[j];
                    }
                }
                conv_out[(long)p * F + f] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int p = 0; p < d; p++) sum += conv_out[(long)p * F + f];
            pool[f] = sum / d;
        }

        // linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * fc_w[(long)c * F + f];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```