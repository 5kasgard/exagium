```hypothesis
Family: label-cnn1d. A tiny 1D CNN with 8 filters of kernel size 3, global average pooling, and a linear classifier. Weight sharing across time exploits translation invariance of anomalies (spike, level shift, frequency change) in sinusoidal windows. The model has ~50 parameters, so inference is faster than label-linear (which has 64*256*2 ~ 32k parameters). If dev accuracy does not exceed label-linear by at least 0.5%, the family is not justified.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input (1,64) -> Conv1d(1,8,k=3,pad=1) -> ReLU -> GlobalAvgPool -> Linear(8,2).
Deterministic: seed 1, single thread, Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format: magic 0x434E4E31, d, C, OC, K; float32 conv_w[OC*K], conv_b[OC], fc_w[OC*C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
OC, K = 8, 3          # 8 output channels, kernel size 3
C = 2                 # classes (fixed by card)
IN_LEN = 64           # input length (fixed by card)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def im2col(x, kernel_size, padding):
    """x: (N, 1, L) -> cols: (N, L, kernel_size) with zero padding."""
    N, _, L = x.shape
    x_pad = np.pad(x, ((0,0),(0,0),(padding,padding)), mode='constant')
    # strides: (stride_N, stride_L, stride_kernel)
    stride_N, stride_C, stride_L = x_pad.strides
    cols = np.lib.stride_tricks.as_strided(
        x_pad, shape=(N, L, kernel_size), strides=(stride_N, stride_L, stride_L)
    )
    return cols.reshape(N * L, kernel_size)  # (N*L, K)

def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == IN_LEN
    assert card["classes"] == C

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, IN_LEN)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # Normalize to [-1, 1]
    X = (X_bytes.astype(np.float32) / 255.0) * 2.0 - 1.0  # (n, 64)
    X = X[:, np.newaxis, :]  # (n, 1, 64)

    rng = np.random.default_rng(SEED)

    # He initialization for conv (ReLU), Xavier for fc
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), size=(OC, K)).astype(np.float32))  # (OC, K)
    conv_b = np.zeros(OC, dtype=np.float32)
    fc_w = (rng.normal(0, math.sqrt(2.0 / OC), size=(OC, C)).astype(np.float32))
    fc_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (b, 1, 64)
            yy = y[idx]         # (b,)
            b = x.shape[0]

            # Forward
            cols = im2col(x, K, 1)                 # (b*64, 3)
            conv_out = cols @ conv_w.T + conv_b    # (b*64, OC)
            conv_out = conv_out.reshape(b, 64, OC).transpose(0, 2, 1)  # (b, OC, 64)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=2)       # (b, OC)
            logits = pool_out @ fc_w + fc_b        # (b, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            dlogits = probs / b                    # (b, C)

            # Backward
            dfc_w = pool_out.T @ dlogits + L2 * fc_w
            dfc_b = dlogits.sum(axis=0)
            dpool = dlogits @ fc_w.T               # (b, OC)

            drelu = dpool[:, :, np.newaxis] / 64.0  # (b, OC, 64)
            drelu[conv_out <= 0] = 0.0

            dconv_out = drelu.transpose(0, 2, 1).reshape(b * 64, OC)  # (b*64, OC)
            dconv_w = dconv_out.T @ cols + L2 * conv_w
            dconv_b = dconv_out.sum(axis=0)

            grads = [dconv_w, dconv_b, dfc_w, dfc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Save weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, IN_LEN, C, OC, K)
    body = (conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wdata;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], OC = hd[3], K = hd[4];
    if (d != 64 || C != 2 || OC != 8 || K != 3) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    size_t expected = 20 + 4 * (OC * K + OC + OC * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(wdata + 20);
    const float *conv_w = p; p += OC * K;
    const float *conv_b = p; p += OC;
    const float *fc_w = p; p += OC * C;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_f[64];
    float conv_out[8][64];
    float pool_out[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Normalize to [-1, 1]
        for (int j = 0; j < 64; j++) in_f[j] = (xi[j] / 255.0f) * 2.0f - 1.0f;

        // Conv1d with padding=1 (zero padding)
        for (int oc = 0; oc < OC; oc++) {
            const float *kw = conv_w + oc * K;
            float b = conv_b[oc];
            for (int t = 0; t < 64; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1; // padding=1
                    float val = (idx >= 0 && idx < 64) ? in_f[idx] : 0.0f;
                    sum += val * kw[kk];
                }
                conv_out[oc][t] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // Global average pooling
        for (int oc = 0; oc < OC; oc++) {
            float sum = 0.0f;
            for (int t = 0; t < 64; t++) sum += conv_out[oc][t];
            pool_out[oc] = sum / 64.0f;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int oc = 0; oc < OC; oc++) sum += pool_out[oc] * fc_w[oc * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```