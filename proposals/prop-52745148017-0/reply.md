```hypothesis
Family: label-tinycnn — a 1D CNN with 8 filters (kernel 5), global average pooling, and a 2-class linear head.
Why: The data are 64-sample quantized sinusoids; anomalies (spike, level shift, frequency change) are local or spectral
deviations that small shared temporal filters detect better than per-position independent weights (label-linear).
Failure signal: dev accuracy ≤ label-linear (≈0.97) or >2× its instruction count.
```
```python
"""label-tinycnn: 1D CNN (8 filters, k=5) + GAP + linear head for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed=1, numpy only)"""
import json, math, struct, sys

import numpy as np

# Architecture
C_IN, C_OUT, K = 1, 8, 5          # 1 input channel, 8 filters, kernel 5
PAD = K // 2                      # same-length output (64)
EPOCHS, BATCH, LR, L2 = 80, 64, 3e-3, 1e-4
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]            # 64
    C = card["classes"]                   # 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-position z-score normalization (learned on train)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)[:, :, None]   # (n, 64, 1)

    rng = np.random.default_rng(SEED)
    # Conv weights: (C_OUT, K, C_IN)
    Wc = (rng.normal(0, math.sqrt(2.0 / (K * C_IN)), (C_OUT, K, C_IN)).astype(np.float32))
    bc = np.zeros(C_OUT, np.float32)
    # FC weights: (C, C_OUT)
    Wf = (rng.normal(0, math.sqrt(2.0 / C_OUT), (C, C_OUT)).astype(np.float32))
    bf = np.zeros(C, np.float32)

    # Adam state
    params = [Wc, bc, Wf, bf]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]                     # (B, 64, 1)
            yy = y[idx]
            B = x.shape[0]

            # Forward conv (same padding)
            xpad = np.pad(x, ((0,0), (PAD, PAD), (0,0)), mode='constant')
            conv_out = np.zeros((B, d, C_OUT), np.float32)
            for f in range(C_OUT):
                for k in range(K):
                    conv_out[:, :, f] += xpad[:, k:k+d, 0] * Wc[f, k, 0]
            conv_out += bc
            h = np.maximum(conv_out, 0)      # ReLU

            # Global average pooling
            gap = h.mean(axis=1)             # (B, C_OUT)

            # FC
            logits = gap @ Wf.T + bf         # (B, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad = probs.copy()
            grad[np.arange(B), yy] -= 1.0
            grad /= B

            # Backprop FC
            grad_Wf = grad.T @ gap + L2 * Wf
            grad_bf = grad.sum(axis=0)
            grad_gap = grad @ Wf             # (B, C_OUT)

            # Backprop ReLU
            grad_h = grad_gap[:, None, :] / d   # (B, 1, C_OUT) broadcast over time
            grad_h = grad_h * (h > 0)           # (B, d, C_OUT)

            # Backprop conv
            grad_Wc = np.zeros_like(Wc)
            grad_bc = np.zeros_like(bc)
            for f in range(C_OUT):
                grad_bc[f] = grad_h[:, :, f].sum()
                for k in range(K):
                    grad_Wc[f, k, 0] = (grad_h[:, :, f] * xpad[:, k:k+d, 0]).sum()
            grad_Wc += L2 * Wc

            grads = [grad_Wc, grad_bc, grad_Wf, grad_bf]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * gr * gr
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    # Magic, d, C_IN, C_OUT, K, C
    hdr = struct.pack("<6i", 0x54434E31, d, C_IN, C_OUT, K, C)
    # Normalization
    norm = mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    # Conv weights (C_OUT, K, C_IN) -> flatten
    conv_w = Wc.transpose(0, 2, 1).astype("<f4").tobytes()   # (C_OUT, C_IN, K)
    conv_b = bc.astype("<f4").tobytes()
    # FC weights (C, C_OUT)
    fc_w = Wf.astype("<f4").tobytes()
    fc_b = bf.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(hdr + norm + conv_w + conv_b + fc_w + fc_b)

if __name__ == "__main__":
    main()
```
```c
/* label-tinycnn inference: ./infer weights.bin in.rec N
 * 1D conv (8 filters, k=5, same pad) -> ReLU -> global avg pool -> linear(8->2) -> argmax */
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
    if (nw < 24 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C_IN = hd[2], C_OUT = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || C_IN != 1 || C_OUT != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected arch\n"); return 3; }
    int PAD = K / 2;

    size_t expected = 24 + (size_t)d * 2 * 4 + (size_t)C_OUT * C_IN * K * 4 + (size_t)C_OUT * 4 + (size_t)C * C_OUT * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mu = (const float *)(wb + 24);
    const float *sd = mu + d;
    const float *Wc = sd + d;                         // [C_OUT][C_IN][K]
    const float *bc = Wc + C_OUT * C_IN * K;
    const float *Wf = bc + C_OUT;                     // [C][C_OUT]
    const float *bf = Wf + C * C_OUT;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64], xpad[64 + 2 * 2], h[64][8], gap[8], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];

        // Pad
        memset(xpad, 0, sizeof(xpad));
        memcpy(xpad + PAD, xn, d * sizeof(float));

        // Conv + ReLU
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < C_OUT; f++) {
                float acc = bc[f];
                for (int kk = 0; kk < K; kk++) {
                    acc += xpad[t + kk] * Wc[(f * C_IN + 0) * K + kk];
                }
                h[t][f] = acc > 0 ? acc : 0;
            }
        }

        // Global average pooling
        for (int f = 0; f < C_OUT; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += h[t][f];
            gap[f] = sum / d;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float acc = bf[c];
            for (int f = 0; f < C_OUT; f++) acc += gap[f] * Wf[c * C_OUT + f];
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