```hypothesis
A 1D CNN with 8 filters (kernel 5), global average pooling, and a linear head will capture local anomaly patterns (spikes, level shifts, frequency changes) better than a linear model. The convolution + ReLU + pooling is cheap (≈2.4k multiply-adds/item) and should raise dev accuracy above label-linear. If dev accuracy does not improve, the hypothesis fails.
```

```python
"""1D CNN family for anomaly detection: 8 filters, kernel 5, global average pooling, linear head.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x434E4E31, d, F, K, C; float32 mean[d], std[d], conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

F = 8          # number of filters
K = 5          # kernel size
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x434E4E31  # 'CNN1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(X, kernel_size):
    """X: (batch, d) -> (batch*(d-kernel_size+1), kernel_size)"""
    n, d = X.shape
    out_len = d - kernel_size + 1
    cols = np.lib.stride_tricks.sliding_window_view(X, window_shape=kernel_size, axis=1)
    return cols.reshape(n * out_len, kernel_size), out_len

def col2im(dcols, n, d, kernel_size, out_len):
    """dcols: (n*out_len, kernel_size) -> (n, d)"""
    dX = np.zeros((n, d), dtype=np.float32)
    dcols = dcols.reshape(n, out_len, kernel_size)
    for k in range(kernel_size):
        dX[:, k:k+out_len] += dcols[:, :, k]
    return dX

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 2 and F == 8 and K == 5

    rng = np.random.default_rng(SEED)
    # per-position z-score
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xn = ((X - mean) / std).astype(np.float32)

    # He init for conv, Xavier for fc
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    out_len = d - K + 1  # 60

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x, yy = Xn[idx], y[idx]
            bsz = x.shape[0]

            # forward
            cols, _ = im2col(x, K)                 # (bsz*out_len, K)
            conv_out = cols @ conv_w.T + conv_b      # (bsz*out_len, F)
            relu_out = np.maximum(conv_out, 0)
            relu_out = relu_out.reshape(bsz, out_len, F)
            pooled = relu_out.mean(axis=1)           # (bsz, F)
            logits = pooled @ fc_w + fc_b            # (bsz, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yy] -= 1.0
            dlogits = probs / bsz                     # (bsz, C)

            # backward
            dfc_w = pooled.T @ dlogits + L2 * fc_w
            dfc_b = dlogits.sum(axis=0)
            dpooled = dlogits @ fc_w.T                # (bsz, F)

            # average pooling backward
            drelu = dpooled[:, None, :] / out_len     # (bsz, out_len, F)
            drelu = drelu.reshape(bsz * out_len, F)

            # ReLU backward
            dconv = drelu * (conv_out > 0)

            # conv backward
            dconv_w = dconv.T @ cols + L2 * conv_w
            dconv_b = dconv.sum(axis=0)
            dcols = dconv @ conv_w                    # (bsz*out_len, K)

            # col2im
            dxn = col2im(dcols, bsz, d, K, out_len)   # (bsz, d)

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    with open(sys.argv[4], "wb") as f:
        f.write(struct.pack("<5i", MAGIC, d, F, K, C))
        f.write(mean.astype("<f4").tobytes())
        f.write(std.astype("<f4").tobytes())
        f.write(conv_w.astype("<f4").tobytes())
        f.write(conv_b.astype("<f4").tobytes())
        f.write(fc_w.astype("<f4").tobytes())
        f.write(fc_b.astype("<f4").tobytes())

if __name__ == "__main__":
    main()
```

```c
/* 1D CNN inference for anomaly: ./infer weights.bin in.rec N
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    const int out_len = d - K + 1;  // 60
    float *conv_out = malloc(sizeof(float) * out_len * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        float xn[64];
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < out_len; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) sum += xn[t + kk] * w[kk];
                conv_out[t * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < out_len; t++) sum += conv_out[t * F + f];
            pooled[f] = sum / out_len;
        }

        // linear head
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * fc_w[f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```