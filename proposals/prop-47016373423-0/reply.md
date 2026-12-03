```hypothesis
A tiny CNN with two 3x3 filters and global average pooling exploits the 2D spatial structure of the 8×8 digits.
It should surpass the linear baseline (0.9613) because convolutions capture local stroke patterns that a per-pixel
linear model cannot. The model has only ~50 parameters, so inference cost stays near the linear model (≈1200 FLOPs/item).
If dev accuracy does not exceed 0.965, the spatial inductive bias is too weak at this resolution.
```

```python
"""label-cnn2: tiny CNN for 8x8 optdigits.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input 1x8x8 -> 2 filters 3x3 (pad=1) -> ReLU -> global avg pool -> linear 2->10.
Deterministic (seed=1), single thread, numpy+stdlib only."""
import json, math, struct, sys

import numpy as np

FILTERS = 2
SEED, LR, BATCH, EPOCHS = 1, 3e-3, 64, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sliding_window_view(x, window_shape, axis):
    """Fallback for numpy < 1.20."""
    from numpy.lib.stride_tricks import as_strided
    in_shape = np.array(x.shape)
    window_shape = np.array(window_shape)
    out_shape = tuple(in_shape) + tuple(window_shape)
    strides = x.strides + tuple(x.strides[ax] for ax in axis)
    return as_strided(x, shape=out_shape, strides=strides, writeable=False)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]  # 64
    assert d == 64

    rng = np.random.default_rng(SEED)
    # Normalize to [0,1]
    X = X.astype(np.float32) / 16.0
    N = X.shape[0]
    X = X.reshape(N, 1, 8, 8)

    # Initialize weights
    conv_W = (rng.uniform(-1, 1, (FILTERS, 9)) * math.sqrt(6.0 / 9)).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    fc_W = (rng.uniform(-1, 1, (FILTERS, C)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_W, conv_b, fc_W, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]
            yy = y[idx]
            n = len(yy)

            # Pad and im2col
            x_pad = np.pad(x, ((0,0),(0,0),(1,1),(1,1)), mode='constant')
            try:
                from numpy.lib.stride_tricks import sliding_window_view as swv
            except ImportError:
                swv = sliding_window_view
            x_col = swv(x_pad, (3,3), axis=(2,3))          # (n,1,8,8,3,3)
            x_col = x_col.reshape(n, 64, 9)                 # (n,64,9)

            # Forward
            conv_out = x_col @ conv_W.T                     # (n,64,FILTERS)
            conv_out = conv_out.reshape(n, FILTERS, 8, 8)
            conv_out += conv_b.reshape(1, FILTERS, 1, 1)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=(2,3))            # (n, FILTERS)
            logits = pool_out @ fc_W + fc_b                 # (n, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            dlogits = probs
            dlogits[np.arange(n), yy] -= 1.0
            dlogits /= n

            # Backward
            dfc_W = pool_out.T @ dlogits                    # (FILTERS, C)
            dfc_b = dlogits.sum(axis=0)                     # (C,)
            dpool = dlogits @ fc_W.T                        # (n, FILTERS)
            drelu = dpool[:, :, None, None] / 64.0          # (n, FILTERS, 1, 1)
            drelu[relu_out <= 0] = 0.0
            dconv_b = drelu.sum(axis=(0,2,3))               # (FILTERS,)
            drelu_flat = drelu.reshape(n, FILTERS, 64).transpose(0,2,1)  # (n,64,FILTERS)
            dconv_W = np.einsum('nij,njk->ik', drelu_flat, x_col)        # (FILTERS,9)

            grads = [dconv_W, dconv_b, dfc_W, dfc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights: magic, d, FILTERS, C; then conv_W, conv_b, fc_W, fc_b (all float32 LE)
    out = struct.pack("<4i", 0x434E4E31, d, FILTERS, C)
    out += conv_W.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_W.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn2 inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (pixel counts 0..16). Output: one byte class 0..9. */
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
    if (nw < 16 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d != 64 || F != 2 || C != 10 || nw != 16 + 4 * (F*9 + F + F*C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *conv_W = (const float *)(hd + 4);
    const float *conv_b = conv_W + F * 9;
    const float *fc_W   = conv_b + F;
    const float *fc_b   = fc_W   + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float pool[2], scores[10];
    float img[8][8], conv_out[2][8][8];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* normalize to [0,1] */
        for (int r = 0; r < 8; r++)
            for (int c = 0; c < 8; c++)
                img[r][c] = xi[r*8 + c] / 16.0f;

        /* convolution with 2 filters, 3x3, pad=1 */
        for (int f = 0; f < F; f++) {
            const float *w = conv_W + f * 9;
            float b = conv_b[f];
            for (int r = 0; r < 8; r++) {
                for (int c = 0; c < 8; c++) {
                    float sum = b;
                    for (int dr = -1; dr <= 1; dr++) {
                        for (int dc = -1; dc <= 1; dc++) {
                            int rr = r + dr, cc = c + dc;
                            float val = (rr >= 0 && rr < 8 && cc >= 0 && cc < 8) ? img[rr][cc] : 0.0f;
                            sum += val * w[(dr+1)*3 + (dc+1)];
                        }
                    }
                    conv_out[f][r][c] = sum > 0.0f ? sum : 0.0f;  // ReLU
                }
            }
        }

        /* global average pooling */
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int r = 0; r < 8; r++)
                for (int c = 0; c < 8; c++)
                    sum += conv_out[f][r][c];
            pool[f] = sum / 64.0f;
        }

        /* fully connected */
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++)
                sum += pool[f] * fc_W[f * C + c];
            scores[c] = sum;
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```