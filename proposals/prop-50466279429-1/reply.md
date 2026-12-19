```hypothesis
Family: label-cnn1 (1D CNN with 8 filters, kernel 5, ReLU, global average pooling, linear head).
Why: Anomalies are local (spike: single-sample ±8σ; frequency change: local period shift; level shift: sustained offset).
A small 1D CNN shares weights across time, jointly processing 5-sample windows to detect these patterns,
while label-linear treats each position independently. 8 filters × kernel 5 + tiny classifier = ~264 B weights,
extremely fast inference (≈2.5k FLOPs/item). Failure mode: if anomalies require >5-sample context or
global phase coherence, accuracy won't beat label-linear.
```
```python
"""label-cnn1: 1D CNN (8 filters, kernel 5, ReLU, global avg pool, linear) for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)"""
import json, math, struct, sys

import numpy as np

FILTERS, KERNEL, SEED = 8, 5, 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100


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
    d = X.shape[1]                       # 64
    assert d == 64 and KERNEL <= d
    rng = np.random.default_rng(SEED)

    # Normalize bytes to [-1, 1] (matches quantizer: (x+4)/8*255 clipped)
    Xf = (X.astype(np.float32) - 127.5) / 127.5        # (n, 64)

    # Initialize CNN params
    W_conv = (rng.uniform(-1, 1, (FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    b_conv = np.zeros(FILTERS, np.float32)
    W_fc   = (rng.uniform(-1, 1, (FILTERS, C)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    b_fc   = np.zeros(C, np.float32)
    params = [W_conv, b_conv, W_fc, b_fc]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xf.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    # Precompute im2col indices for valid convolution: output length = d - KERNEL + 1 = 60
    out_len = d - KERNEL + 1
    col_idx = np.arange(KERNEL)[None, :] + np.arange(out_len)[:, None]   # (60, 5)

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xf[idx]                    # (b, 64)
            yy = y[idx]

            # im2col: (b, 60, 5)
            x_col = x[:, col_idx]

            # Conv: (b, 60, 5) @ (5, F) -> (b, 60, F)
            conv = np.tensordot(x_col, W_conv.T, axes=([2], [1])) + b_conv   # (b, 60, F)
            h = np.maximum(conv, 0)                                            # ReLU

            # Global average pool: (b, F)
            pooled = h.mean(axis=1)

            # FC: (b, F) @ (F, C) -> (b, C)
            logits = pooled @ W_fc + b_fc

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)                 # (b, C)

            # FC grads
            grad_W_fc = pooled.T @ grad_logits + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)

            # Backprop through pool: (b, F) -> (b, 60, F)
            grad_pooled = grad_logits @ W_fc.T                                 # (b, F)
            grad_h = grad_pooled[:, None, :] / out_len                         # (b, 60, F)

            # Backprop through ReLU
            grad_conv = grad_h * (conv > 0)

            # Conv grads
            # grad_W_conv: (5, F) = (b, 60, 5).T @ (b, 60, F) summed over batch
            grad_W_conv = np.tensordot(x_col.transpose(0, 2, 1), grad_conv, axes=([0, 1], [0, 1])) + L2 * W_conv
            grad_b_conv = grad_conv.sum(axis=(0, 1))

            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights: magic, d, FILTERS, KERNEL, C, then W_conv[F,5], b_conv[F], W_fc[F,C], b_fc[C]
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, FILTERS, KERNEL, C)
    body = (W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() +
            b_fc.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1 inference: ./infer weights.bin in.rec N
 * 1D CNN: 8 filters, kernel 5, ReLU, global avg pool, linear to 2 classes. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int out_len = d - K + 1;                    // 60
    size_t exp = 20 + 4L * ((long)F * K + F + (long)F * C + C);
    if (nw != exp) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, exp); return 3; }

    const float *W_conv = (const float *)(hd + 5);
    const float *b_conv = W_conv + (long)F * K;
    const float *W_fc   = b_conv + F;
    const float *b_fc   = W_fc + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = (float *)malloc(sizeof(float) * out_len * F);
    float *pooled   = (float *)malloc(sizeof(float) * F);
    float *logits   = (float *)malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize to [-1, 1] and compute convolution
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K;
            float bf = b_conv[f];
            for (int t = 0; t < out_len; t++) {
                float acc = bf;
                for (int kk = 0; kk < K; kk++) {
                    float xv = (xi[t + kk] - 127.5f) / 127.5f;
                    acc += xv * wf[kk];
                }
                conv_out[t * F + f] = acc > 0.0f ? acc : 0.0f;   // ReLU
            }
        }

        // Global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < out_len; t++) sum += conv_out[t * F + f];
            pooled[f] = sum / out_len;
        }

        // FC layer
        for (int c = 0; c < C; c++) {
            float acc = b_fc[c];
            for (int f = 0; f < F; f++) acc += pooled[f] * W_fc[f * C + c];
            logits[c] = acc;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```