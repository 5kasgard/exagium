```hypothesis
Family: label-tconv1d (1D temporal convolution + global max-pool + linear). The anomalies (spike, level shift, frequency change) are local or structural temporal patterns that 1D convolutions capture efficiently. Per-position z-scoring preserves the ordinal quantization; a small bank of learned filters (16×kernel5) + global max-pool yields a 16-dim temporal summary that a tiny linear head classifies. This should exceed 0.988 dev accuracy at ~30k instructions/item (lighter than the 51k best). Failure: if accuracy ≤0.985 or instructions >50k.
```
```python
"""label-tconv1d: 1D temporal convolution (16 filters, kernel 5) + global max-pool + linear head.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Per-position z-score normalization like label-linear, then conv1d-ReLU-global_max_pool-linear.
Exported weights: magic 0x54434E31, d, F, K, C; float32 mean[d], std[d], W_conv[F][K], b_conv[F], W_fc[F][C], b_fc[C]."""
import json, math, struct, sys

import numpy as np

F, K, SEED = 16, 5, 1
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
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Per-position z-score (ordinal only per card)
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)  # (N, d)

    # Initialize conv weights: (F, K)
    W_conv = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    # FC weights: (F, C)
    W_fc = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    N = Xn.shape[0]
    out_len = d - K + 1  # 60
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / N))):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B, d)
            yy = y[idx]          # (B,)

            # Conv1d: (B, d) -> (B, out_len, F)
            conv_out = np.zeros((len(idx), out_len, F), np.float32)
            for f in range(F):
                w = W_conv[f]    # (K,)
                for i in range(out_len):
                    conv_out[:, i, f] = (x[:, i:i+K] * w).sum(axis=1)
            conv_out += b_conv
            h = np.maximum(conv_out, 0)  # ReLU

            # Global max pool over time: (B, F)
            pooled = h.max(axis=1)

            # FC: (B, F) -> (B, C)
            logits = pooled @ W_fc + b_fc

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)  # (B, C)

            # FC gradients
            grad_W_fc = pooled.T @ grad_logits + L2 * W_fc
            grad_b_fc = grad_logits.sum(axis=0)

            # Backprop through pool: only max positions get gradient
            grad_pooled = grad_logits @ W_fc.T  # (B, F)
            grad_h = np.zeros_like(h)
            for b in range(len(idx)):
                for f in range(F):
                    t_max = h[b, :, f].argmax()
                    grad_h[b, t_max, f] = grad_pooled[b, f]

            # ReLU mask
            grad_h *= (h > 0)

            # Conv gradients
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(F):
                grad_b_conv[f] = grad_h[:, :, f].sum()
                for k in range(K):
                    grad_W_conv[f, k] = (grad_h[:, :, f] * x[:, k:k+out_len]).sum()
            grad_W_conv += L2 * W_conv

            grads = [grad_W_conv, grad_b_conv, grad_W_fc, grad_b_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, F, K, C; mean[d], std[d], W_conv[F][K], b_conv[F], W_fc[F][C], b_fc[C]
    magic = 0x54434E31  # 'TCN1'
    header = struct.pack("<5i", magic, d, F, K, C)
    body = (mu.astype("<f4").tobytes() +
            sd.astype("<f4").tobytes() +
            W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_fc.astype("<f4").tobytes() +
            b_fc.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-tconv1d inference: ./infer weights.bin in.rec N
 * 1D conv (F filters, kernel K) + ReLU + global max-pool + linear. Input: d bytes per record. Output: 1 byte class. */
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
    if (nw < 20 || hd[0] != 0x54434E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (C < 1 || C > 256 || F < 1 || K < 1 || K > d) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int out_len = d - K + 1;

    // Expected size: 20 + 4*(d + d + F*K + F + F*C + C)
    long expected = 20 + 4L * (2L*d + (long)F*K + F + (long)F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * out_len * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / std[j];

        // Conv1d + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + (long)f * K;
            float bf = b_conv[f];
            for (int t = 0; t < out_len; t++) {
                float sum = bf;
                for (int kk = 0; kk < K; kk++) sum += xn[t + kk] * wf[kk];
                conv_out[t * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global max pool
        for (int f = 0; f < F; f++) {
            float mx = conv_out[f];
            for (int t = 1; t < out_len; t++) {
                float v = conv_out[t * F + f];
                if (v > mx) mx = v;
            }
            pooled[f] = mx;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float sum = b_fc[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * W_fc[(long)f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```