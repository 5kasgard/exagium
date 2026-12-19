```hypothesis
Family: label-conv1d (tiny 1D CNN for time-series anomaly detection).
Why: The 64-sample quantized sinusoids have local temporal anomalies (spike, level shift, frequency change). A 1D convolution with 8 filters of kernel 5 captures these patterns; global average pooling gives a fixed 8-d representation, followed by a 2-class linear layer. Total ~66 parameters, so inference is a few hundred FLOPs/item – far cheaper than an MLP while modeling locality.
Failure: If dev accuracy ≤ label-linear or CPU cost per item is higher, the family is not justified.
```

```python
"""label-conv1d: tiny 1D CNN for fixed-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: input (64,1) -> Conv1D(8 filters, kernel=5, stride=1, padding=same) -> ReLU
-> GlobalAvgPool -> Linear(2) -> logits.
Exported weights.bin: magic 0x434E5631, d, C, F, K; float32 conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-4, 32, 60
F, K = 8, 5          # filters, kernel size
PAD = K // 2         # same padding

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    C = card["classes"]                 # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Normalize to [-1, 1]
    Xf = (X.astype(np.float32) - 127.5) / 127.5   # (n, d)
    Xf = Xf[:, :, None]                            # (n, d, 1)

    rng = np.random.default_rng(SEED)
    # He init for conv
    conv_w = rng.normal(0, math.sqrt(2.0 / (K * 1)), (F, K, 1)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):   # x: (B, d, 1)
        B = x.shape[0]
        # Conv1D same padding
        x_pad = np.pad(x, ((0,0), (PAD, PAD), (0,0)), mode='constant')
        # im2col: (B, d, K)
        cols = np.lib.stride_tricks.sliding_window_view(x_pad, (K,1), axis=(1,2)).reshape(B, d, K)
        # (B, d, K) @ (F, K, 1) -> (B, d, F)
        conv = np.einsum('bdk,fki->bdi', cols, conv_w) + conv_b
        h = np.maximum(conv, 0)                       # ReLU
        pool = h.mean(axis=1)                         # (B, F)
        logits = pool @ fc_w + fc_b                   # (B, C)
        return logits, pool, h, conv

    def softmax_cross_entropy(logits, y):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(len(y)), y] + 1e-12).mean()
        grad = probs
        grad[np.arange(len(y)), y] -= 1.0
        grad /= len(y)
        return loss, grad.astype(np.float32)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xf[idx], y[idx]
            logits, pool, h, conv = forward(xb)
            loss, dlogits = softmax_cross_entropy(logits, yb)

            # Backprop
            # fc
            dfc_w = pool.T @ dlogits + L2 * fc_w
            dfc_b = dlogits.sum(0)
            dpool = dlogits @ fc_w.T                    # (B, F)

            # pool -> h
            dh = dpool[:, None, :] / d                  # (B, 1, F) broadcast to (B, d, F)

            # ReLU
            dh *= (conv > 0)

            # Conv
            xb_pad = np.pad(xb, ((0,0), (PAD, PAD), (0,0)), mode='constant')
            cols = np.lib.stride_tricks.sliding_window_view(xb_pad, (K,1), axis=(1,2)).reshape(-1, K, 1)
            dconv = dh.reshape(-1, F)                   # (B*d, F)
            dconv_w = np.einsum('bki,bf->fki', cols, dconv) + L2 * conv_w
            dconv_b = dconv.sum(0)

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]
            t = epoch * (n // BATCH + 1) + s // BATCH + 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export
    magic = 0x434E5631  # 'CNV1'
    header = struct.pack("<5i", magic, d, C, F, K)
    body = (conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic 0x434E5631, int32 d, C, F, K; float32 conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]. */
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
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int PAD = K / 2;
    long expected = 20L + 4L * ((long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += F * K;
    const float *conv_b = p; p += F;
    const float *fc_w = p; p += F * C;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * d * F);
    float *pool = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize to [-1,1]
        float xf[64];
        for (int j = 0; j < d; j++) xf[j] = (xi[j] - 127.5f) / 127.5f;

        // Conv1D same padding
        for (int f = 0; f < F; f++) {
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - PAD;
                    float val = (idx >= 0 && idx < d) ? xf[idx] : 0.0f;
                    sum += val * conv_w[f * K + kk];
                }
                h[t * F + f] = sum > 0.0f ? sum : 0.0f;  // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float s = 0.0f;
            for (int t = 0; t < d; t++) s += h[t * F + f];
            pool[f] = s / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float s = fc_b[c];
            for (int f = 0; f < F; f++) s += pool[f] * fc_w[f * C + c];
            logits[c] = s;
        }

        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(h); free(pool); free(logits);
    if (x) free(x);
    free(hd);
    return 0;
}
```