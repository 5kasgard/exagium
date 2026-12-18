```hypothesis
Family: label-conv1d – a tiny 1D convolutional network (8 filters, kernel 3, global max-pool, linear head).
Why: Anomalies are local (spikes) or global (level/frequency shifts) temporal patterns; a small CNN captures them with translation invariance and far fewer parameters than label-linear's per-position embeddings.
Failure signal: If dev accuracy does not exceed label-linear, the family is not justified.
```

```python
"""label-conv1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x434E5631, d, C, K, F; then float32 arrays:
conv_w[F][K], conv_b[F], lin_w[F][C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
K = 3          # kernel size
F = 8          # number of filters
PAD = 1        # padding to keep length 64

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X_bytes.shape[1]
    C = card["classes"]
    assert d == 64 and C == 2 and card["input"]["bytes"] == 64

    # Normalize to [-1, 1]
    X = (X_bytes.astype(np.float32) - 127.5) / 127.5   # (N, 64)
    N = X.shape[0]

    rng = np.random.default_rng(SEED)

    # He initialization
    conv_w = (rng.normal(0, math.sqrt(2.0 / (1 * K)), (F, K)).astype(np.float32))
    conv_b = np.zeros(F, np.float32)
    lin_w  = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    lin_b  = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    # Adam state: (m, v) for each param
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward_batch(xb):  # xb: (B, 64)
        B = xb.shape[0]
        # pad
        xp = np.pad(xb, ((0,0),(PAD,PAD)), mode='constant')  # (B, 66)
        # conv: (B, F, 64)
        conv_out = np.zeros((B, F, d), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, f, :] += xp[:, k:k+d] * conv_w[f, k]
            conv_out[:, f, :] += conv_b[f]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # global max pool over time -> (B, F)
        pooled = conv_out.max(axis=2)
        # linear
        scores = pooled @ lin_w + lin_b  # (B, C)
        return scores, pooled, conv_out

    def softmax_cross_entropy_grad(scores, yb):
        # scores (B, C), yb (B,)
        B = scores.shape[0]
        max_s = scores.max(axis=1, keepdims=True)
        exp_s = np.exp(scores - max_s)
        probs = exp_s / exp_s.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return probs / B  # (B, C)

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / N))
    for epoch in range(max_epochs):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]
            yb = y[idx]

            scores, pooled, conv_out = forward_batch(xb)
            grad_scores = softmax_cross_entropy_grad(scores, yb)  # (B, C)

            # Backprop linear
            grad_lin_w = pooled.T @ grad_scores + L2 * lin_w
            grad_lin_b = grad_scores.sum(axis=0)
            grad_pooled = grad_scores @ lin_w.T  # (B, F)

            # Backprop max pool: route gradient to max positions
            grad_conv_out = np.zeros_like(conv_out)
            for b in range(len(idx)):
                for f in range(F):
                    max_pos = np.argmax(conv_out[b, f])
                    grad_conv_out[b, f, max_pos] = grad_pooled[b, f]

            # Backprop ReLU
            grad_conv_out[conv_out <= 0] = 0

            # Backprop conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                for k in range(K):
                    grad_conv_w[f, k] = np.sum(grad_conv_out[:, f, :] * xp[idx][:, k:k+d]) + L2 * conv_w[f, k]
                grad_conv_b[f] = np.sum(grad_conv_out[:, f, :])

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    magic = 0x434E5631  # "CNV1"
    out = struct.pack("<5i", magic, d, C, K, F)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: magic 0x434E5631, int32 d, C, K, F; float32 conv_w[F][K], conv_b[F], lin_w[F][C], lin_b[C]. */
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
    int d = hd[1], C = hd[2], K = hd[3], F = hd[4];
    if (d != 64 || C != 2 || K != 3 || F != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + (long)(F*K + F + F*C + C) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *conv_w = (const float *)(hd + 5);
    const float *conv_b = conv_w + F * K;
    const float *lin_w  = conv_b + F;
    const float *lin_b  = lin_w  + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *pooled = malloc(F * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize to [-1, 1] and pad (conceptually)
        // We'll compute conv directly with boundary checks.
        for (int f = 0; f < F; f++) pooled[f] = -INFINITY;

        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1; // padding=1
                    float val = (idx >= 0 && idx < d) ? (xi[idx] - 127.5f) / 127.5f : 0.0f;
                    acc += val * conv_w[f * K + kk];
                }
                if (acc < 0) acc = 0; // ReLU
                if (acc > pooled[f]) pooled[f] = acc;
            }
        }

        for (int c = 0; c < C; c++) {
            float acc = lin_b[c];
            for (int f = 0; f < F; f++) acc += pooled[f] * lin_w[f * C + c];
            scores[c] = acc;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```