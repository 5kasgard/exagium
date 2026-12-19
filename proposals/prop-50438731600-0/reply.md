```hypothesis
Family: label-cnn1d (1D convolutional network for time-series anomaly detection).
Why: The task involves detecting local anomalies (spikes, frequency changes) and global shifts in 64-sample sinusoids. A small 1D CNN with kernel size 3 can capture local temporal patterns, while global max pooling aggregates evidence across the window. This should outperform a linear model on the same per-position normalized inputs with minimal extra cost (8 filters, ~178 parameters). 
Failure signal: If dev accuracy does not exceed label-linear by at least 1% or inference cost per item exceeds 2x label-linear, the architecture is too heavy for the gain.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences (anomaly detection).
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score normalization -> Conv1D(8 filters, kernel=3, valid) -> ReLU -> GlobalMaxPool -> Dense(2) -> Softmax.
Exported weights: magic 0x434E4E31, d, kernel, out_ch, C; float32 mean[d], std[d], W_conv[out_ch][kernel], b_conv[out_ch], W_dense[out_ch][C], b_dense[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 32
EPOCHS = 50
KERNEL = 3
OUT_CH = 8

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    assert d == 64 and C == 2 and KERNEL == 3

    rng = np.random.default_rng(SEED)

    # Normalization per position
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0) + 1e-6
    Xn = (Xf - mean) / std  # (N, d)

    # Model parameters
    # Conv: (out_ch, 1, kernel) -> we store as (out_ch, kernel)
    W_conv = rng.normal(0, math.sqrt(2.0 / (1 * KERNEL)), (OUT_CH, KERNEL)).astype(np.float32)
    b_conv = np.zeros(OUT_CH, np.float32)
    # Dense: (out_ch, C)
    W_dense = rng.normal(0, math.sqrt(2.0 / OUT_CH), (OUT_CH, C)).astype(np.float32)
    b_dense = np.zeros(C, np.float32)

    # Adam state
    params = [W_conv, b_conv, W_dense, b_dense]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    N = Xn.shape[0]
    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x = Xn[idx]          # (B, d)
            yy = y[idx]          # (B,)
            B = x.shape[0]

            # Forward
            # Conv valid: output length = d - KERNEL + 1 = 62
            conv_out = np.zeros((B, 62, OUT_CH), np.float32)
            for f in range(OUT_CH):
                for k in range(KERNEL):
                    conv_out[:, :, f] += x[:, k:k+62] * W_conv[f, k]
            conv_out += b_conv
            h = np.maximum(conv_out, 0)  # ReLU
            # Global max pool
            pool_max = np.max(h, axis=1)  # (B, OUT_CH)
            # Argmax indices for backprop
            pool_argmax = np.argmax(h, axis=1)  # (B, OUT_CH)
            # Dense
            logits = pool_max @ W_dense + b_dense  # (B, C)
            # Softmax
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Loss gradient
            dlogits = probs.copy()
            dlogits[np.arange(B), yy] -= 1.0
            dlogits /= B

            # Backward
            # Dense
            dW_dense = pool_max.T @ dlogits + L2 * W_dense
            db_dense = dlogits.sum(axis=0)
            dpool = dlogits @ W_dense.T  # (B, OUT_CH)

            # Global max pool: scatter gradient to max positions
            dconv_out = np.zeros_like(conv_out)
            for b in range(B):
                for f in range(OUT_CH):
                    pos = pool_argmax[b, f]
                    dconv_out[b, pos, f] = dpool[b, f]

            # ReLU
            dconv_out *= (conv_out > 0)

            # Conv
            dW_conv = np.zeros_like(W_conv)
            db_conv = np.zeros_like(b_conv)
            for f in range(OUT_CH):
                for k in range(KERNEL):
                    dW_conv[f, k] = np.sum(dconv_out[:, :, f] * x[:, k:k+62]) + L2 * W_conv[f, k]
                db_conv[f] = np.sum(dconv_out[:, :, f])

            grads = [dW_conv, db_conv, dW_dense, db_dense]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, KERNEL, OUT_CH, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_dense.astype("<f4").tobytes()
    out += b_dense.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0/1). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], kernel = hd[2], out_ch = hd[3], C = hd[4];
    if (d != 64 || kernel != 3 || out_ch != 8 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (2L * d + out_ch * kernel + out_ch + out_ch * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std = ptr; ptr += d;
    const float *W_conv = ptr; ptr += out_ch * kernel;
    const float *b_conv = ptr; ptr += out_ch;
    const float *W_dense = ptr; ptr += out_ch * C;
    const float *b_dense = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(62 * out_ch * sizeof(float));
    float *pool_max = malloc(out_ch * sizeof(float));
    int *pool_argmax = malloc(out_ch * sizeof(int));
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        float xn[64];
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // Conv valid
        for (int f = 0; f < out_ch; f++) {
            const float *wf = W_conv + f * kernel;
            float bf = b_conv[f];
            for (int t = 0; t < 62; t++) {
                float sum = bf;
                for (int kk = 0; kk < kernel; kk++) sum += xn[t + kk] * wf[kk];
                conv_out[t * out_ch + f] = sum > 0 ? sum : 0; // ReLU fused
            }
        }

        // Global max pool
        for (int f = 0; f < out_ch; f++) {
            float maxv = -1e30f; int maxp = 0;
            for (int t = 0; t < 62; t++) {
                float v = conv_out[t * out_ch + f];
                if (v > maxv) { maxv = v; maxp = t; }
            }
            pool_max[f] = maxv;
            pool_argmax[f] = maxp; // not used in inference
        }

        // Dense
        for (int c = 0; c < C; c++) {
            float sum = b_dense[c];
            for (int f = 0; f < out_ch; f++) sum += pool_max[f] * W_dense[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```