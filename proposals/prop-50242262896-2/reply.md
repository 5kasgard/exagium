```hypothesis
Family: label-conv1d – a tiny 1D CNN (8 filters, kernel 5) with global average pooling.
Why: anomalies are local temporal patterns (spikes, level shifts, frequency changes) that convolutional filters capture better than per‑position linear weights.
Failure sign: dev accuracy ≤ label‑linear (≈0.95) or inference cost > 2× label‑linear.
```

```python
"""label-conv1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1d(1->F, kernel=K, ReLU) -> GlobalAvgPool -> Linear(2).
Exported as: magic 0x434F4E56, d, F, K, C; float32 mean[d], std[d], W_conv[F*K], b_conv[F], W_lin[C*F], b_lin[C]."""
import json, math, struct, sys

import numpy as np

F = 8          # number of filters
K = 5          # kernel size
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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

    # per-position normalization
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_norm = ((X.astype(np.float32) - mu) / sd)[:, :, None]  # (n, d, 1)

    # He initialization for ReLU
    W_conv = (rng.normal(0, math.sqrt(2.0 / K), (F, K)).astype(np.float32))
    b_conv = np.zeros(F, np.float32)
    W_lin = (rng.normal(0, math.sqrt(2.0 / F), (C, F)).astype(np.float32))
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_norm.shape[0]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]          # (b, d, 1)
            yy = y[idx]

            # forward
            # conv: (b, d-K+1, F)
            conv_out = np.zeros((len(idx), d - K + 1, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += x[:, k:k + d - K + 1, 0] * W_conv[f, k]
            conv_out += b_conv
            h = np.maximum(conv_out, 0)  # ReLU
            pool = h.mean(axis=1)        # (b, F)
            logits = pool @ W_lin.T + b_lin  # (b, C)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            probs /= len(yy)  # (b, C)

            # backward
            grad_W_lin = probs.T @ pool + L2 * W_lin
            grad_b_lin = probs.sum(axis=0)
            grad_pool = probs @ W_lin  # (b, F)
            grad_h = grad_pool[:, None, :] / (d - K + 1)  # (b, 1, F)
            grad_h = grad_h * (h > 0)  # ReLU grad
            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(F):
                for k in range(K):
                    grad_W_conv[f, k] = np.sum(x[:, k:k + d - K + 1, 0] * grad_h[:, 0, f]) + L2 * W_conv[f, k]
                grad_b_conv[f] = np.sum(grad_h[:, 0, f])

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # pack weights
    magic = 0x434F4E56  # 'CONV'
    header = struct.pack("<5i", magic, d, F, K, C)
    payload = mu.tobytes() + sd.tobytes()
    payload += W_conv.astype("<f4").tobytes() + b_conv.astype("<f4").tobytes()
    payload += W_lin.astype("<f4").tobytes() + b_lin.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + payload)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d=64). Output: one byte class (0/1). */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (C != 2 || d != 64 || F != 8 || K != 5) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (2L * d + F * K + F + C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *conv_out = malloc((d - K + 1) * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        float xnorm[64];
        for (int j = 0; j < d; j++) xnorm[j] = (xi[j] - mean[j]) / std[j];

        // conv + ReLU
        int out_len = d - K + 1;
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < out_len; t++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) sum += xnorm[t + kk] * W_conv[f * K + kk];
                conv_out[t * F + f] = sum > 0 ? sum : 0;
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < out_len; t++) sum += conv_out[t * F + f];
            pool[f] = sum / out_len;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = b_lin[c];
            for (int f = 0; f < F; f++) sum += pool[f] * W_lin[c * F + f];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```