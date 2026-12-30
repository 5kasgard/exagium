```hypothesis
Family: label-conv1d – a tiny 1D CNN with kernel size 3, 16 filters, ReLU, global average pooling, and a linear head.  
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns; a width-3 convolution captures them better than per-sample linear models while adding only ~100 parameters.  
Falsification: If dev accuracy does not exceed label-linear by ≥0.5 % (absolute), the extra complexity is not justified.
```

```python
"""label-conv1d: 1D CNN (kernel=3, 16 filters) + global avg pool + linear head.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy+stdlib only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (tuned on the last 20% of train.in, then fixed)
KERNEL = 3
FILTERS = 16
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 100
SEED = 1
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
MAGIC = 0x434F4E56  # 'CONV'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, k):
    """x: (n, d) -> (n, d, k) with zero padding (same)."""
    n, d = x.shape
    pad = k // 2
    xp = np.pad(x, ((0, 0), (pad, pad)), mode='constant')
    # Use stride_tricks for a view
    from numpy.lib.stride_tricks import as_strided
    shape = (n, d, k)
    strides = (xp.strides[0], xp.strides[1], xp.strides[1])
    return as_strided(xp, shape=shape, strides=strides)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Per-position normalization (on full training set)
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = ((Xf - mean) / std).astype(np.float32)  # (n, d)

    # Initialize parameters
    # conv_w: (F, k), conv_b: (F)
    # fc_w: (F, C), fc_b: (C)
    scale = math.sqrt(6.0 / (KERNEL + FILTERS))
    conv_w = rng.uniform(-scale, scale, (FILTERS, KERNEL)).astype(np.float32)
    conv_b = np.zeros(FILTERS, np.float32)
    scale2 = math.sqrt(6.0 / (FILTERS + C))
    fc_w = rng.uniform(-scale2, scale2, (FILTERS, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    # Precompute im2col windows for all data (small enough)
    windows = im2col(Xn, KERNEL)  # (n, d, KERNEL)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            win = windows[idx]          # (b, d, k)
            yy = y[idx]                 # (b,)
            b = len(yy)

            # Forward
            conv_out = np.einsum('bdk,fk->bdf', win, conv_w) + conv_b   # (b, d, F)
            relu_out = np.maximum(conv_out, 0)
            pooled = relu_out.mean(axis=1)                              # (b, F)
            logits = pooled @ fc_w + fc_b                               # (b, C)

            # Softmax + cross-entropy gradient
            max_log = logits.max(axis=1, keepdims=True)
            exp_log = np.exp(logits - max_log)
            probs = exp_log / exp_log.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            dlogits = (probs / b).astype(np.float32)                    # (b, C)

            # Backward
            dfc_w = pooled.T @ dlogits                                  # (F, C)
            dfc_b = dlogits.sum(axis=0)                                 # (C,)
            dpooled = dlogits @ fc_w.T                                  # (b, F)
            drelu = dpooled[:, None, :] / d                             # (b, d, F)
            drelu *= (conv_out > 0).astype(np.float32)
            dconv_w = np.einsum('bdk,bdf->fk', win, drelu)              # (F, k)
            dconv_b = drelu.sum(axis=(0, 1))                            # (F,)

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                g += L2 * p
                m[i] = BETA1 * m[i] + (1 - BETA1) * g
                v[i] = BETA2 * v[i] + (1 - BETA2) * (g * g)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Pack weights
    # Header: magic, d, KERNEL, FILTERS, C
    header = struct.pack("<5i", MAGIC, d, KERNEL, FILTERS, C)
    # mean[d], std[d] as float32
    mean_b = mean.astype(np.float32).tobytes()
    std_b = std.astype(np.float32).tobytes()
    # conv_w (F, k), conv_b (F), fc_w (F, C), fc_b (C)
    conv_w_b = conv_w.astype(np.float32).tobytes()
    conv_b_b = conv_b.astype(np.float32).tobytes()
    fc_w_b = fc_w.astype(np.float32).tobytes()
    fc_b_b = fc_b.astype(np.float32).tobytes()

    out = header + mean_b + std_b + conv_w_b + conv_b_b + fc_w_b + fc_b_b
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output record: 1 byte (class index). */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d <= 0 || K != 3 || F <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected_floats = 2L * d + (long)F * K + F + (long)F * C + C;
    if (nw != 20 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *conv_w = ptr; ptr += (long)F * K;
    const float *conv_b = ptr; ptr += F;
    const float *fc_w   = ptr; ptr += (long)F * C;
    const float *fc_b   = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pool_sum = (float *)malloc(sizeof(float) * F);
    float *logits   = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize and convolve
        for (int f = 0; f < F; f++) pool_sum[f] = 0.0f;

        for (int j = 0; j < d; j++) {
            float xn = (xi[j] - mean[j]) / std[j];
            // convolution with kernel size 3, padding zeros
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                // kk = 0 -> left neighbor (j-1)
                if (j > 0) {
                    float xn_left = (xi[j-1] - mean[j-1]) / std[j-1];
                    sum += xn_left * conv_w[f * K + 0];
                }
                // kk = 1 -> center (j)
                sum += xn * conv_w[f * K + 1];
                // kk = 2 -> right neighbor (j+1)
                if (j + 1 < d) {
                    float xn_right = (xi[j+1] - mean[j+1]) / std[j+1];
                    sum += xn_right * conv_w[f * K + 2];
                }
                // ReLU
                if (sum < 0.0f) sum = 0.0f;
                pool_sum[f] += sum;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) pool_sum[f] /= d;

        // Linear layer
        for (int c = 0; c < C; c++) {
            float val = fc_b[c];
            for (int f = 0; f < F; f++) val += pool_sum[f] * fc_w[f * C + c];
            logits[c] = val;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(pool_sum); free(logits);
    return 0;
}
```