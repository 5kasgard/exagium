```hypothesis
Family: label-conv1d (1D convolution + global max pooling + linear). Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a small 1D CNN captures better than per-byte linear models. With 16 filters of kernel size 5, ReLU, global max pooling over 64 steps, and a 2-class linear head, the model has ~260 parameters, trains in seconds, and infers in ~2000 cycles/item. If dev accuracy does not exceed label-linear by at least 1%, the inductive bias is insufficient for this signal.
```
```python
"""label-conv1d: 1D CNN for fixed-size byte sequences (anomaly detection).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-byte z-score -> Conv1d(1, 16, kernel=5, padding=2) -> ReLU
-> GlobalMaxPool over time -> Linear(16, 2).
Exported weights: magic 0x434E5631, d, H, C, K; float32 mean[d], std[d],
conv_w[H][K], conv_b[H], lin_w[H][C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
H = 16          # number of filters
K = 5           # kernel size
PAD = K // 2    # padding to keep length 64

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
    assert d == 64
    C = card["classes"]
    assert C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # per-byte z-score statistics
    mu = X_bytes.mean(axis=0).astype(np.float32)
    sd = X_bytes.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    # normalize to float32 [n, d]
    X = ((X_bytes.astype(np.float32) - mu) / sd)

    rng = np.random.default_rng(SEED)

    # initialize weights
    # conv: [H, K]
    conv_w = (rng.uniform(-1, 1, (H, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    # linear: [H, C]
    lin_w = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # [B, d]
            yy = y[idx]         # [B]

            # forward: conv1d with padding
            # x_padded: [B, d + 2*PAD]
            x_pad = np.pad(x, ((0,0), (PAD, PAD)), mode='constant')
            # conv output: [B, d, H]
            conv_out = np.zeros((len(idx), d, H), np.float32)
            for h in range(H):
                w = conv_w[h]   # [K]
                b = conv_b[h]
                # vectorized convolution for this filter
                for k in range(K):
                    conv_out[:, :, h] += x_pad[:, k:k+d] * w[k]
                conv_out[:, :, h] += b
            # ReLU
            h_act = np.maximum(conv_out, 0)
            # global max pooling over time -> [B, H]
            pooled = h_act.max(axis=1)
            # linear
            logits = pooled @ lin_w + lin_b  # [B, C]

            # softmax + cross-entropy gradient
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)  # [B, C]

            # backward linear
            grad_lin_w = pooled.T @ grad_logits + L2 * lin_w    # [H, C]
            grad_lin_b = grad_logits.sum(axis=0)                # [C]
            grad_pooled = grad_logits @ lin_w.T                 # [B, H]

            # backward ReLU
            grad_h_act = np.zeros_like(h_act)
            # max pooling gradient: route to argmax positions
            argmax_t = h_act.argmax(axis=1)  # [B, H]
            for b in range(len(idx)):
                for h in range(H):
                    grad_h_act[b, argmax_t[b, h], h] = grad_pooled[b, h]
            grad_h_act[h_act <= 0] = 0.0

            # backward conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for h in range(H):
                grad_conv_b[h] = grad_h_act[:, :, h].sum()
                for k in range(K):
                    grad_conv_w[h, k] = (grad_h_act[:, :, h] * x_pad[:, k:k+d]).sum()
                grad_conv_w[h] += L2 * conv_w[h]

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # header: magic, d, H, C, K
    header = struct.pack("<5i", 0x434E5631, d, H, C, K)
    body = (
        mu.astype("<f4").tobytes() +
        sd.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        lin_w.astype("<f4").tobytes() +
        lin_b.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte class (0 or 1).
 * Weights format: magic 0x434E5631, d, H, C, K; float32 mean[d], std[d],
 * conv_w[H][K], conv_b[H], lin_w[H][C], lin_b[C]. */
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], K = hd[4];
    int PAD = K / 2;
    if (d != 64 || C != 2 || K != 5 || H != 16) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (2L*d + (long)H*K + H + (long)H*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)H * K;
    const float *lin_w  = conv_b + H;
    const float *lin_b  = lin_w  + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * d * H);
    float *pooled = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv1d with padding, ReLU, and global max pooling fused
        for (int h = 0; h < H; h++) pooled[h] = -1e30f;
        for (int j = 0; j < d; j++) {
            for (int h = 0; h < H; h++) {
                float acc = conv_b[h];
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - PAD;
                    float val = (idx >= 0 && idx < d) ? x_norm[idx] : 0.0f;
                    acc += val * conv_w[(long)h * K + kk];
                }
                float relu = acc > 0.0f ? acc : 0.0f;
                if (relu > pooled[h]) pooled[h] = relu;
            }
        }

        // linear
        for (int c = 0; c < C; c++) logits[c] = lin_b[c];
        for (int h = 0; h < H; h++) {
            for (int c = 0; c < C; c++) {
                logits[c] += pooled[h] * lin_w[(long)h * C + c];
            }
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_norm); free(conv_out); free(pooled); free(logits);
    return 0;
}
```