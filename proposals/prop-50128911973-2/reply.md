```hypothesis
Family: label-cnn1d. A tiny 1D CNN (8 filters, kernel 3, global max pooling, linear) with per-position input normalization. Captures local temporal patterns (spikes, frequency shifts) better than linear models. If dev accuracy does not exceed label-linear by >1% or inference cost exceeds 2x, the approach fails.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: per-position z-score -> conv1d(8 filters, kernel=3, pad=1) -> ReLU -> global max pool -> linear(2).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=100.
Weights format: magic=0x434E4E31, d, F, K, C; float32 mean[d], std[d], conv_w[F*K], conv_b[F], linear_w[F*C], linear_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
FILTERS = 8
KERNEL = 3  # must be 3 for padding=1 to keep length 64
PADDING = 1

rng = np.random.default_rng(SEED)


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
    assert d == 64 and C == 2 and FILTERS == 8 and KERNEL == 3

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-position normalization stats from all training data
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (n, d)

    # parameter initialization
    # conv_w: (F, K), conv_b: (F,)
    scale = math.sqrt(6.0 / (KERNEL + FILTERS))
    conv_w = rng.uniform(-scale, scale, (FILTERS, KERNEL)).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    # linear_w: (F, C), linear_b: (C,)
    scale2 = math.sqrt(6.0 / (FILTERS + C))
    linear_w = rng.uniform(-scale2, scale2, (FILTERS, C)).astype(np.float32)
    linear_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, linear_w, linear_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # pre-allocate buffers for forward/backward
    # we'll allocate inside loop to avoid shape issues

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B, d)
            yy = y[idx]          # (B,)
            B = x.shape[0]

            # ----- forward -----
            # conv: (B, d, F)
            conv_out = np.zeros((B, d, FILTERS), np.float32)
            for f in range(FILTERS):
                w = conv_w[f]
                b = conv_b[f]
                # vectorized convolution with zero padding
                # t=0: only w[1]*x[:,0] + w[2]*x[:,1]
                conv_out[:, 0, f] = x[:, 0] * w[1] + x[:, 1] * w[2] + b
                # t=d-1: w[0]*x[:,-2] + w[1]*x[:,-1]
                conv_out[:, -1, f] = x[:, -2] * w[0] + x[:, -1] * w[1] + b
                # middle
                conv_out[:, 1:-1, f] = (x[:, :-2] * w[0] + x[:, 1:-1] * w[1] + x[:, 2:] * w[2] + b)

            # ReLU
            relu_out = np.maximum(conv_out, 0)

            # global max pool + argmax
            pool_out = np.max(relu_out, axis=1)           # (B, F)
            pool_argmax = np.argmax(relu_out, axis=1)     # (B, F)

            # linear
            logits = pool_out @ linear_w + linear_b       # (B, C)

            # softmax cross-entropy loss
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # gradient of loss w.r.t logits
            dlogits = probs
            dlogits[np.arange(B), yy] -= 1.0
            dlogits /= B

            # ----- backward -----
            # linear
            dlinear_w = pool_out.T @ dlogits              # (F, C)
            dlinear_b = dlogits.sum(axis=0)               # (C,)
            dpool = dlogits @ linear_w.T                  # (B, F)

            # max pool: scatter gradients to argmax positions
            drelu = np.zeros_like(relu_out)
            for b in range(B):
                for f in range(FILTERS):
                    t_idx = pool_argmax[b, f]
                    drelu[b, t_idx, f] = dpool[b, f]

            # ReLU
            drelu *= (conv_out > 0)

            # conv
            dconv_w = np.zeros_like(conv_w)
            dconv_b = np.zeros_like(conv_b)
            for f in range(FILTERS):
                df = drelu[:, :, f]   # (B, d)
                dconv_b[f] = df.sum()
                # kernel gradients
                # w[0] connects x[t-1] to out[t]
                dconv_w[f, 0] = np.sum(x[:, :-2] * df[:, 1:-1]) + np.sum(x[:, -2] * df[:, -1])  # t=d-1 uses x[-2]
                # w[1] connects x[t] to out[t]
                dconv_w[f, 1] = np.sum(x[:, 1:-1] * df[:, 1:-1]) + np.sum(x[:, 0] * df[:, 0]) + np.sum(x[:, -1] * df[:, -1])
                # w[2] connects x[t+1] to out[t]
                dconv_w[f, 2] = np.sum(x[:, 2:] * df[:, 1:-1]) + np.sum(x[:, 1] * df[:, 0])

            # L2 regularization gradients
            dconv_w += L2 * conv_w
            dlinear_w += L2 * linear_w

            grads = [dconv_w, dconv_b, dlinear_w, dlinear_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # ----- write weights -----
    # magic, d, F, K, C
    header = struct.pack("<5i", 0x434E4E31, d, FILTERS, KERNEL, C)
    # all arrays as little-endian float32
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        linear_w.astype("<f4").tobytes() +
        linear_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic=0x434E4E31, d, F, K, C; float32 mean[d], std[d], conv_w[F*K], conv_b[F], linear_w[F*C], linear_b[C]. */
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
    uint8_t *wdata = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wdata;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + (size_t)(d + d + F*K + F + F*C + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *inv_std = ptr; ptr += d;   // we will store 1/std to avoid division
    const float *conv_w = ptr; ptr += F * K;
    const float *conv_b = ptr; ptr += F;
    const float *linear_w = ptr; ptr += F * C;
    const float *linear_b = ptr;

    // precompute 1/std
    float inv_std_arr[64];
    for (int i = 0; i < d; i++) inv_std_arr[i] = 1.0f / inv_std[i];

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize input
        float xn[64];
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) * inv_std_arr[j];
        }

        // conv + ReLU + global max pool per filter
        float pool_max[8];
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            float max_val = -1e30f;
            // t = 0
            float val = xn[0] * w[1] + xn[1] * w[2] + b;
            if (val > max_val) max_val = val;
            // t = 1..d-2
            for (int t = 1; t < d - 1; t++) {
                val = xn[t-1] * w[0] + xn[t] * w[1] + xn[t+1] * w[2] + b;
                if (val > max_val) max_val = val;
            }
            // t = d-1
            val = xn[d-2] * w[0] + xn[d-1] * w[1] + b;
            if (val > max_val) max_val = val;
            // ReLU
            pool_max[f] = max_val > 0.0f ? max_val : 0.0f;
        }

        // linear layer
        float logits[2] = {linear_b[0], linear_b[1]};
        for (int f = 0; f < F; f++) {
            logits[0] += pool_max[f] * linear_w[f * C + 0];
            logits[1] += pool_max[f] * linear_w[f * C + 1];
        }

        // argmax (first max wins)
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```