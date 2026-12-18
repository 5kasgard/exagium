```hypothesis
Family: label-tcn1 (1-layer Temporal Convolutional Network). Learns 16 causal 1D filters (kernel=5) over the 64-sample window, ReLU, global max-pool, then 2-class linear head. Anomalies (spike, level shift, frequency change) are local temporal patterns; convolutions detect them with translation invariance. ~5k FLOPs/item. Fails if per-position statistics suffice (i.e., anomalies are not local) or if 16 filters overfit the 4000 training windows.
```
```python
"""label-tcn1: 1D temporal conv (16 filters, kernel 5) + global max pool + linear head.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1)"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
F, K = 16, 5          # filters, kernel size
C = 2                 # classes (fixed by card)
PAD = K // 2          # same padding -> output length 64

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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Normalize: zero-center and scale per position (like label-linear)
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)   # [n, d]

    # Parameters
    # conv_w: [F, K], conv_b: [F], fc_w: [F, C], fc_b: [C]
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w   = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b   = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward_batch(xb):          # xb [b, d]
        bsz = xb.shape[0]
        # conv1d same padding
        # manual im2col for small kernel
        col = np.zeros((bsz, d, K), np.float32)
        for k in range(K):
            idx = np.arange(d) + k - PAD
            idx = np.clip(idx, 0, d - 1)
            col[:, :, k] = xb[:, idx]
        # [bsz, d, K] @ [F, K]^T -> [bsz, d, F]
        conv_out = col @ conv_w.T + conv_b
        relu = np.maximum(conv_out, 0)
        # global max pool over time -> [bsz, F]
        pooled = relu.max(axis=1)
        # fc
        logits = pooled @ fc_w + fc_b
        return logits, pooled, relu, col

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, pooled, relu, col = forward_batch(xb)
            g = softmax_grad(logits, yb)                    # [b, C]
            # fc grads
            g_fc_w = pooled.T @ g + L2 * fc_w
            g_fc_b = g.sum(axis=0)
            # back to pooled
            g_pooled = g @ fc_w.T                           # [b, F]
            # max pool backprop: only max positions get gradient
            g_relu = np.zeros_like(relu)
            max_idx = relu.argmax(axis=1)                   # [b, F]
            for b in range(g_pooled.shape[0]):
                g_relu[b, max_idx[b], np.arange(F)] = g_pooled[b]
            # ReLU backprop
            g_relu[relu <= 0] = 0
            # conv grads
            # col [b, d, K], g_relu [b, d, F] -> g_conv_w [F, K]
            g_conv_w = np.zeros_like(conv_w)
            for f in range(F):
                g_conv_w[f] = (col[:, :, :] * g_relu[:, :, f:f+1]).sum(axis=(0,1))
            g_conv_w += L2 * conv_w
            g_conv_b = g_relu.sum(axis=(0,1))

            grads = [g_conv_w, g_conv_b, g_fc_w, g_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export weights: magic, d, F, K, C, then conv_w, conv_b, fc_w, fc_b (all float32 LE)
    conv_w, conv_b, fc_w, fc_b = params
    magic = 0x54434E31  # 'TCN1'
    hdr = struct.pack("<5i", magic, d, F, K, C)
    body = (conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    # Also store normalization params (mu, sd) as float32
    body += np.array(mu, dtype="<f4").tobytes() + np.array(sd, dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(hdr + body)

if __name__ == "__main__":
    main()
```
```c
/* label-tcn1 inference: ./infer weights.bin in.rec N
 * 1D conv (F filters, kernel K, same padding) -> ReLU -> global max pool -> linear -> argmax.
 * Weights layout (little-endian):
 *   int32 magic(0x54434E31), d, F, K, C
 *   float32 conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]
 *   float32 mu[d], sd[d]  (per-position normalization) */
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int PAD = K / 2;
    long expected = 20L + 4L * ((long)F * K + F + (long)F * C + C + 2 * d);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += F * K;
    const float *conv_b = p; p += F;
    const float *fc_w   = p; p += F * C;
    const float *fc_b   = p; p += C;
    const float *mu     = p; p += d;
    const float *sd     = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];
        // conv1d same padding
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - PAD;
                    if (idx < 0) idx = 0;
                    else if (idx >= d) idx = d - 1;
                    acc += xn[idx] * conv_w[f * K + kk];
                }
                conv_out[t * F + f] = acc > 0 ? acc : 0;  // ReLU
            }
        }
        // global max pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f];
            for (int t = 1; t < d; t++) {
                float v = conv_out[t * F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }
        // fc
        for (int c = 0; c < C; c++) {
            float acc = fc_b[c];
            for (int f = 0; f < F; f++) acc += pooled[f] * fc_w[f * C + c];
            logits[c] = acc;
        }
        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```