```hypothesis
Family: label-conv1d (1D CNN with global max pooling). Anomalies (spikes, level shifts, frequency changes) are local temporal patterns; a kernel-3 convolution learns translation-invariant detectors, and max pooling selects the strongest anomaly response across the 64-step window. This should beat per-position linear models on accuracy while adding only ~3k FLOPs/item. Failure: dev accuracy ≤ label-linear or inference cost >2× label-linear.
```
```python
"""label-conv1d: 1D CNN (kernel=3, 16 ch, ReLU, global max pool, linear) for 64-byte ordinal windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed=1, single thread)
Exports: magic 0x314E4F43, d=64, C=2, K=3, OC=16; float32 mean[64], std[64], W_conv[16,3], b_conv[16], W_fc[2,16], b_fc[2]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
K, OC = 3, 16  # kernel size, output channels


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
    rng = np.random.default_rng(SEED)

    # per-position z-score on full train set
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X.astype(np.float32) - mu) / sd)[:, :, None]  # (n, d, 1)

    n = Z.shape[0]
    # He init
    W_conv = (rng.normal(0, math.sqrt(2.0 / (1 * K)), (OC, 1, K))).astype(np.float32)
    b_conv = np.zeros(OC, np.float32)
    W_fc = (rng.normal(0, math.sqrt(2.0 / OC), (C, OC))).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(z):
        # z: (B, d, 1)
        B = z.shape[0]
        # conv1d padding=1
        pad = K // 2
        zp = np.pad(z, ((0, 0), (pad, pad), (0, 0)), mode='constant')
        # im2col: (B, d, K)
        cols = np.lib.stride_tricks.sliding_window_view(zp, (K, 1), axis=(1, 2)).squeeze(-1)  # (B, d, K)
        # (B, d, K) @ (OC, K)^T -> (B, d, OC)
        conv_out = np.einsum('bdk,ock->bdo', cols, W_conv[:, 0, :]) + b_conv  # (B, d, OC)
        relu = np.maximum(conv_out, 0)
        # global max pool over time
        pooled = relu.max(axis=1)  # (B, OC)
        logits = pooled @ W_fc.T + b_fc  # (B, C)
        return logits, relu, pooled

    def softmax_grad(logits, yy):
        P = np.exp(logits - logits.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits, relu, pooled = forward(z)
            g_logits = softmax_grad(logits, yy)  # (B, C)

            # fc grads
            g_W_fc = g_logits.T @ pooled + L2 * W_fc
            g_b_fc = g_logits.sum(axis=0)

            # pooled grad
            g_pooled = g_logits @ W_fc  # (B, OC)

            # relu grad
            g_relu = np.zeros_like(relu)
            g_relu[np.arange(relu.shape[0])[:, None], np.arange(relu.shape[1])[None, :], :] = g_pooled[:, None, :]
            g_relu[relu <= 0] = 0

            # conv grads
            # g_relu: (B, d, OC)
            # cols: (B, d, K)
            # need g_W_conv[OC, K] += sum_B,d g_relu[b,d,oc] * cols[b,d,k]
            g_W_conv = np.einsum('bdo,bdk->ok', g_relu, cols) + L2 * W_conv[:, 0, :]
            g_W_conv = g_W_conv[:, None, :]  # (OC, 1, K)
            g_b_conv = g_relu.sum(axis=(0, 1))

            grads = [g_W_conv, g_b_conv, g_W_fc, g_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    magic = 0x314E4F43  # 'CON1' little-endian
    out = struct.pack("<5i", magic, d, C, K, OC)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes() + b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class (0/1). Weights: CON1 magic, d=64, C=2, K=3, OC=16. */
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
    if (nw < 20 || hd[0] != 0x314E4F43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3], OC = hd[4];
    if (d != 64 || C != 2 || K != 3 || OC != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + (long)d * 4 * 2 + (long)OC * K * 4 + (long)OC * 4 + (long)C * OC * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *sd = mean + d;
    const float *W_conv = sd + d;                 // [OC, K]
    const float *b_conv = W_conv + (long)OC * K;  // [OC]
    const float *W_fc = b_conv + OC;              // [C, OC]
    const float *b_fc = W_fc + (long)C * OC;      // [C]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float normed[64];
    float conv_out[64][16];
    float pooled[16];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            float v = (float)xi[j];
            normed[j] = (v - mean[j]) / sd[j];
        }

        // conv1d with padding=1 (pad with 0.0)
        for (int oc = 0; oc < OC; oc++) {
            for (int t = 0; t < d; t++) {
                float acc = b_conv[oc];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1; // K=3, pad=1
                    float w = W_conv[(long)oc * K + kk];
                    if (idx >= 0 && idx < d) acc += normed[idx] * w;
                }
                conv_out[t][oc] = acc > 0.0f ? acc : 0.0f; // ReLU
            }
        }

        // global max pool over time
        for (int oc = 0; oc < OC; oc++) {
            float m = conv_out[0][oc];
            for (int t = 1; t < d; t++) if (conv_out[t][oc] > m) m = conv_out[t][oc];
            pooled[oc] = m;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = b_fc[c];
            for (int oc = 0; oc < OC; oc++) acc += pooled[oc] * W_fc[(long)c * OC + oc];
            logits[c] = acc;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```