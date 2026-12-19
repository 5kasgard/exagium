```hypothesis
The anomaly detection task involves temporal patterns (spikes, level shifts, frequency changes) that a linear per-byte model cannot capture well. A tiny 1D CNN with 4 filters of kernel size 5 learns local temporal features (edges, oscillations) and, with global max pooling, detects anomalies anywhere in the 64-sample window. The model has only ~34 learned parameters plus global normalization, so inference is extremely fast (a few hundred FLOPs per item). If it does not beat label-linear on dev accuracy, it indicates the anomalies are not captured by local temporal patterns or that per-byte z-scoring already captures sufficient statistics.
```

```python
"""label-tinycnn: Tiny 1D CNN for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input (d bytes) -> global normalization -> conv1d (F filters, kernel K, padding same, ReLU)
-> global max pool over time -> linear (C classes). Exported as per-byte lookup-free weights.
Deterministic: seed 1, single thread, Adam lr 1e-3, L2 1e-4, minibatch 64, epochs min(100, ceil(600000/n)).
Weights format: magic 0x4E4E4354, int32 d,F,K,C; float32 mean,std; float32 conv_W[F][K], conv_b[F], lin_W[F][C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-3, 1e-4, 64, 600000, 100
F, K = 4, 5  # filters, kernel size (odd)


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
    d = X.shape[1]
    C = card["classes"]
    assert d == 64 and C == 2 and K % 2 == 1

    rng = np.random.default_rng(SEED)

    # Global normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean()
    std = Xf.std() or 1.0
    Xn = (Xf - mean) / std  # (n, d)

    n = Xn.shape[0]
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    # Initialize parameters
    # conv_W: (F, K) He normal for ReLU
    conv_W = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    conv_b = np.zeros(F, np.float32)
    # lin_W: (F, C) Xavier normal
    lin_W = (rng.normal(0, math.sqrt(2.0 / (F + C)), (F, C)).astype(np.float32))
    lin_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, lin_W, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    pad = K // 2
    Xp = np.pad(Xn, ((0, 0), (pad, pad)), mode='constant')  # (n, d+2*pad)

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xp[idx]          # (B, d+2*pad)
            yy = y[idx]          # (B,)
            B = x.shape[0]

            # Forward
            # conv: (B, d, F)
            conv_out = np.zeros((B, d, F), np.float32)
            for f in range(F):
                w = conv_W[f]
                for i in range(d):
                    conv_out[:, i, f] = (x[:, i:i+K] * w).sum(axis=1)
            conv_out += conv_b
            relu_out = np.maximum(conv_out, 0.0)
            # max pool over time -> (B, F)
            pool_out = relu_out.max(axis=1)
            pool_argmax = relu_out.argmax(axis=1)  # (B, F)
            # linear
            logits = pool_out @ lin_W + lin_b  # (B, C)

            # Softmax cross-entropy loss and gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B  # (B, C)

            # Backward linear
            grad_lin_W = pool_out.T @ grad_logits + L2 * lin_W
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ lin_W.T  # (B, F)

            # Backward max pool
            grad_relu = np.zeros_like(relu_out)
            for f in range(F):
                grad_relu[np.arange(B), pool_argmax[:, f], f] = grad_pool[:, f]

            # Backward ReLU
            grad_conv = grad_relu * (conv_out > 0)

            # Backward conv
            grad_conv_W = np.zeros_like(conv_W)
            grad_conv_b = grad_conv.sum(axis=(0, 1))
            for f in range(F):
                for i in range(d):
                    grad_conv_W[f] += (x[:, i:i+K].T @ grad_conv[:, i, f])
            grad_conv_W += L2 * conv_W

            grads = [grad_conv_W, grad_conv_b, grad_lin_W, grad_lin_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x4E4E4354  # 'TCNN'
    header = struct.pack("<5i", magic, d, F, K, C)
    body = struct.pack("<2f", mean, std)
    body += conv_W.astype("<f4").tobytes()
    body += conv_b.astype("<f4").tobytes()
    body += lin_W.astype("<f4").tobytes()
    body += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-tinycnn inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class (0 or 1). */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x4E4E4354) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 4 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + 2*4 + (size_t)F*K*4 + F*4 + (size_t)F*C*4 + C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *ptr = (const float *)(wbuf + 20);
    float mean = ptr[0], std = ptr[1]; ptr += 2;
    const float *conv_W = ptr; ptr += F * K;
    const float *conv_b = ptr; ptr += F;
    const float *lin_W = ptr; ptr += F * C;
    const float *lin_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool_out = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    int pad = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) xnorm[j] = (xi[j] - mean) / std;

        // Conv + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_W + f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - pad;
                    float val = (idx >= 0 && idx < d) ? xnorm[idx] : 0.0f;
                    sum += val * w[kk];
                }
                conv_out[t * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Max pool over time
        for (int f = 0; f < F; f++) {
            float maxv = conv_out[f];
            for (int t = 1; t < d; t++) {
                float v = conv_out[t * F + f];
                if (v > maxv) maxv = v;
            }
            pool_out[f] = maxv;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * lin_W[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(wbuf); free(x); free(xnorm); free(conv_out); free(pool_out); free(logits);
    return 0;
}
```