```hypothesis
Family: label-cnn1d. A 1D convolutional network with per-position embeddings (kernel=3, 16 filters, embedding dim 8) followed by global average pooling and a linear classifier. The 8x8 digit images have strong local spatial correlations (strokes, loops) that a small convolution can capture, while linear/MLP models treat pixels independently. The model has ~130k parameters (smaller than label-linear's 160k) and inference cost dominated by 64*3*8*16 ≈ 25k multiply-adds, expected to be ~2x label-linear's instructions. If dev accuracy ≤ 0.965, the added complexity does not justify the cost.
```

```python
import json, math, struct, sys
import numpy as np

# hyperparameters (fixed, no tuning needed)
D = 8          # embedding dimension per position
F = 16         # number of conv filters
K = 3          # kernel size (odd)
EPOCHS = 20
BATCH = 64
LR = 3e-3
L2 = 1e-4
SEED = 1
MAGIC = 0x434E4E31  # 'CNN1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sliding_window_view(x, window_shape, axis):
    # simple implementation for 3D tensor (B, L, D) -> (B, L, K, D) with zero padding
    B, L, D = x.shape
    K = window_shape[0]
    pad = K // 2
    x_pad = np.pad(x, ((0,0), (pad,pad), (0,0)), mode='constant')
    strides = x_pad.strides
    new_shape = (B, L, K, D)
    new_strides = (strides[0], strides[1], strides[1], strides[2])
    return np.lib.stride_tricks.as_strided(x_pad, shape=new_shape, strides=new_strides, writeable=False)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 10

    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.normal(0, 0.01, (d, 256, D))).astype(np.float32)          # (64, 256, D)
    W_conv = (rng.normal(0, math.sqrt(2.0/(K*D)), (K, D, F))).astype(np.float32)  # (3, D, F)
    b_conv = np.zeros(F, np.float32)
    W_out = (rng.normal(0, math.sqrt(2.0/F), (F, C))).astype(np.float32)   # (F, C)
    b_out = np.zeros(C, np.float32)

    params = [emb, W_conv, b_conv, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, 64) uint8
            yb = y[idx]          # (B,)
            B = len(idx)

            # forward
            # embedding lookup: (B, 64, D)
            e = emb[np.arange(d)[:, None], xb.T].transpose(1,0,2)  # (B, 64, D)
            # conv1d with padding=1
            windows = sliding_window_view(e, (K, D), axis=1)       # (B, 64, 3, D)
            conv = np.einsum('bijk,jkf->bif', windows, W_conv) + b_conv  # (B, 64, F)
            h = np.maximum(conv, 0)                                # ReLU
            pool = h.mean(axis=1)                                  # (B, F)
            logits = pool @ W_out + b_out                          # (B, C)

            # softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # gradient of loss w.r.t logits
            dlogits = probs.copy()
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            # backward
            dW_out = pool.T @ dlogits + L2 * W_out
            db_out = dlogits.sum(axis=0)
            dpool = dlogits @ W_out.T                              # (B, F)
            dh = dpool[:, None, :] / 64.0                          # (B, 1, F)
            dconv = dh * (h > 0)                                   # (B, 64, F)

            # conv gradients
            dW_conv = np.einsum('bijk,bif->jkf', windows, dconv) + L2 * W_conv
            db_conv = dconv.sum(axis=(0,1))
            dwindows = np.einsum('bif,jkf->bijk', dconv, W_conv)   # (B, 64, 3, D)

            # propagate to padded embeddings
            dpadded = np.zeros((B, 66, D), np.float32)
            for k in range(K):
                dpadded[:, k:k+64, :] += dwindows[:, :, k, :]
            demb = dpadded[:, 1:65, :]                             # (B, 64, D)

            # embedding gradients: scatter-add
            demb_flat = demb.reshape(-1, D)                        # (B*64, D)
            idx_flat = xb.T.ravel()                                # (B*64,)
            pos_flat = np.repeat(np.arange(d), B)                  # (B*64,)
            demb_table = np.zeros_like(emb)
            np.add.at(demb_table, (pos_flat, idx_flat), demb_flat)

            grads = [demb_table, dW_conv, db_conv, dW_out, db_out]

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, D, F, K, C; then emb, W_conv, b_conv, W_out, b_out (all float32 little-endian)
    header = struct.pack("<6i", MAGIC, d, D, F, K, C)
    blob = header
    blob += emb.astype("<f4").tobytes()
    blob += W_conv.astype("<f4").tobytes()
    blob += b_conv.astype("<f4").tobytes()
    blob += W_out.astype("<f4").tobytes()
    blob += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)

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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || K != 3 || D != 8 || F != 16 || C != 10) {
        fprintf(stderr, "unexpected dims: d=%d D=%d F=%d K=%d C=%d\n", d, D, F, K, C); return 3;
    }
    long expected = 24 + 4L * ((long)d * 256 * D + (long)K * D * F + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *W_conv = emb + (long)d * 256 * D;
    const float *b_conv = W_conv + (long)K * D * F;
    const float *W_out = b_conv + F;
    const float *b_out = W_out + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(64 * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // convolution + ReLU
        for (int p = 0; p < 64; p++) {
            for (int f = 0; f < F; f++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < 3; kk++) {
                    int src = p + kk - 1;
                    if (src >= 0 && src < 64) {
                        unsigned char val = xi[src];
                        const float *e = emb + ((long)src * 256 + val) * D;
                        const float *w = W_conv + ((long)kk * D + 0) * F + f;
                        for (int dd = 0; dd < D; dd++) {
                            sum += e[dd] * w[dd * F];
                        }
                    }
                }
                conv_out[p * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int p = 0; p < 64; p++) sum += conv_out[p * F + f];
            pool[f] = sum / 64.0f;
        }

        // linear classifier
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int f = 0; f < F; f++) sum += pool[f] * W_out[(long)f * C + c];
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