```hypothesis
Family: label-cnn1d (1D convolutional network). Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that convolutional filters can capture better than per-byte linear models. The model uses 8 filters of kernel size 5, global average pooling, and a linear classifier. If dev accuracy does not exceed label-linear, the anomalies may not be sufficiently local or the model overfits the small training set.
```
```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, numpy only.
Architecture: input (64) -> conv1d(8 filters, kernel=5, pad=2) -> ReLU -> global avg pool -> linear(2) -> softmax.
Exported weights: magic 0x434E4E31, d, nf, ks, C, mean, std, conv_w[nf*ks], conv_b[nf], lin_w[nf*C], lin_b[C] (all float32)."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 100
L2 = 1e-5
NF = 8          # number of filters
KS = 5          # kernel size
PAD = 2         # padding to keep length 64

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def conv1d_forward(x, w, b):
    # x: (N, 64), w: (NF, KS), b: (NF,)
    N, L = x.shape
    out = np.zeros((N, L, NF), dtype=np.float32)
    for f in range(NF):
        for k in range(KS):
            idx = k - PAD
            if idx < 0:
                # left padding: zeros
                src = x[:, :L+idx]  # actually idx negative, so :L+idx is :L-|idx|
                dst = out[:, -idx:, f]
                dst += src * w[f, k]
            elif idx >= L:
                # right padding: zeros (no contribution because kernel extends beyond)
                pass
            else:
                out[:, idx:idx+L, f] += x * w[f, k]  # but x is (N,L), need broadcasting
                # Actually simpler: use stride tricks? We'll do a manual loop over time for clarity.
    # The above is messy; let's do a simple double loop over time and filters.
    # Given small sizes, we can do:
    out = np.zeros((N, L, NF), dtype=np.float32)
    for f in range(NF):
        for t in range(L):
            s = 0.0
            for k in range(KS):
                idx = t + k - PAD
                if 0 <= idx < L:
                    s += x[:, idx] * w[f, k]
            out[:, t, f] = s + b[f]
    return out

def conv1d_backward(x, grad_out, w, b):
    # x: (N, L), grad_out: (N, L, NF)
    N, L = x.shape
    grad_w = np.zeros((NF, KS), dtype=np.float32)
    grad_b = np.zeros(NF, dtype=np.float32)
    grad_x = np.zeros((N, L), dtype=np.float32)
    for f in range(NF):
        grad_b[f] = grad_out[:, :, f].sum()
        for k in range(KS):
            idx_shift = k - PAD
            # grad_w[f, k] = sum_{n,t} grad_out[n,t,f] * x[n, t+idx_shift] (if valid)
            g = 0.0
            for t in range(L):
                idx = t + idx_shift
                if 0 <= idx < L:
                    g += np.dot(grad_out[:, t, f], x[:, idx])
            grad_w[f, k] = g
        # grad_x: for each t, sum over k where t = t_out + k - PAD => t_out = t - k + PAD
        for t in range(L):
            s = 0.0
            for k in range(KS):
                t_out = t - k + PAD
                if 0 <= t_out < L:
                    s += grad_out[:, t_out, f] * w[f, k]
            grad_x[:, t] += s
    return grad_x, grad_w, grad_b

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    N, d = X_bytes.shape
    assert d == 64

    # Normalize input
    X = X_bytes.astype(np.float32)
    mean = X.mean()
    std = X.std() or 1.0
    X = (X - mean) / std

    rng = np.random.default_rng(SEED)
    # Initialize weights
    conv_w = rng.normal(0, math.sqrt(2.0 / (KS)), (NF, KS)).astype(np.float32)
    conv_b = np.zeros(NF, dtype=np.float32)
    lin_w = rng.normal(0, math.sqrt(2.0 / NF), (NF, C)).astype(np.float32)
    lin_b = np.zeros(C, dtype=np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]
            yy = y[idx]
            bsz = len(idx)

            # Forward
            conv_out = conv1d_forward(x, conv_w, conv_b)  # (bsz, 64, NF)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=1)  # (bsz, NF)
            logits = pool_out @ lin_w + lin_b  # (bsz, C)
            # Softmax
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            # Loss gradient
            grad_logits = probs
            grad_logits[np.arange(bsz), yy] -= 1.0
            grad_logits /= bsz

            # Backward linear
            grad_lin_w = pool_out.T @ grad_logits + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ lin_w.T  # (bsz, NF)

            # Backward pooling (global average)
            grad_relu = grad_pool[:, None, :] / 64.0  # (bsz, 1, NF) broadcast to (bsz, 64, NF)
            # Backward ReLU
            grad_conv = grad_relu * (conv_out > 0)
            # Backward conv
            grad_x, grad_conv_w, grad_conv_b = conv1d_backward(x, grad_conv, conv_w, conv_b)
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i2f", magic, d, NF, KS, C, mean, std)
    body = (conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class index). */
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
    if (nw < 24) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x434E4E31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], NF = hd[2], KS = hd[3], C = hd[4];
    if (d != 64 || NF != 8 || KS != 5 || C != 2) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    float *fp = (float *)(hd + 5);
    float mean = fp[0], std = fp[1];
    float *conv_w = fp + 2;
    float *conv_b = conv_w + NF * KS;
    float *lin_w = conv_b + NF;
    float *lin_b = lin_w + NF * C;
    size_t expected = 24 + 4 * (2 + NF * KS + NF + NF * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc(64 * NF * sizeof(float));
    float *pool_out = malloc(NF * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize and compute convolution
        for (int f = 0; f < NF; f++) {
            float sum = 0.0f;
            for (int t = 0; t < 64; t++) {
                float acc = 0.0f;
                for (int kk = 0; kk < KS; kk++) {
                    int idx = t + kk - 2; // PAD=2
                    if (idx >= 0 && idx < 64) {
                        float val = (xi[idx] - mean) / std;
                        acc += val * conv_w[f * KS + kk];
                    }
                }
                acc += conv_b[f];
                if (acc < 0) acc = 0.0f; // ReLU
                conv_out[t * NF + f] = acc;
            }
        }

        // Global average pooling
        for (int f = 0; f < NF; f++) {
            float s = 0.0f;
            for (int t = 0; t < 64; t++) s += conv_out[t * NF + f];
            pool_out[f] = s / 64.0f;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float s = lin_b[c];
            for (int f = 0; f < NF; f++) s += pool_out[f] * lin_w[f * C + c];
            logits[c] = s;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```