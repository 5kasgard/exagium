```hypothesis
Family: label-cnn1d (1D convolution + global pooling + linear head).
Why: The anomaly signal is a structured 64-step sinusoid; local patterns (spike, level shift, frequency change) are translation-invariant and low-frequency. A tiny 1D CNN with 8 filters of kernel 5, ReLU, global average pooling, and a linear head captures these motifs with far fewer parameters than a full MLP, and the convolution maps naturally to the existing per-byte lookup-table inference style.
Failure signal: Dev accuracy ≤ label-linear (≈90%) or inference cost > 2× label-linear.
```

```python
"""label-cnn1d: 1D CNN with per-byte z-scoring, 8 filters×kernel 5, ReLU, global avg pool, linear head.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only."""
import json, math, struct, sys

import numpy as np

FILTERS = 8
KERNEL = 5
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
    d = X.shape[1]                     # 64
    rng = np.random.default_rng(SEED)

    # per-byte z-scoring (same as label-linear)
    mean = X.mean(axis=0).astype(np.float32)
    std  = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xn = (X.astype(np.float32) - mean) / std               # (n, d)

    # --- CNN parameters ---
    # W_conv: (FILTERS, KERNEL)  -- initialized with He uniform
    W_conv = (rng.uniform(-1, 1, (FILTERS, KERNEL)) *
              math.sqrt(6.0 / KERNEL)).astype(np.float32)
    b_conv = np.zeros(FILTERS, np.float32)
    # Linear head: (FILTERS, C)
    W_lin  = (rng.uniform(-1, 1, (FILTERS, C)) *
              math.sqrt(6.0 / FILTERS)).astype(np.float32)
    b_lin  = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    steps_per_epoch = math.ceil(n / BATCH)
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = Xn[idx]                       # (B, d)
            yy = y[idx]

            # ---- forward conv (valid, no padding) ----
            B = xb.shape[0]
            L = d - KERNEL + 1                 # 60
            conv_out = np.zeros((B, FILTERS, L), np.float32)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    conv_out[:, f, :] += xb[:, k:k+L] * W_conv[f, k]
            conv_out += b_conv[:, None]
            relu_out = np.maximum(conv_out, 0)                 # (B, F, L)
            pool_out = relu_out.mean(axis=2)                   # (B, F)
            logits = pool_out @ W_lin + b_lin                  # (B, C)

            # ---- backward ----
            g_logits = softmax_grad(logits, yy)                # (B, C)
            g_W_lin  = pool_out.T @ g_logits + L2 * W_lin      # (F, C)
            g_b_lin  = g_logits.sum(axis=0)                    # (C,)
            g_pool   = g_logits @ W_lin.T                      # (B, F)
            g_relu   = g_pool[:, :, None] * (conv_out > 0)     # (B, F, L)
            g_W_conv = np.zeros_like(W_conv)
            g_b_conv = np.zeros_like(b_conv)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    g_W_conv[f, k] = (xb[:, k:k+L] * g_relu[:, f, :]).sum() + L2 * W_conv[f, k]
                g_b_conv[f] = g_relu[:, f, :].sum()
            grads = [g_W_conv, g_b_conv, g_W_lin, g_b_lin]

            # ---- Adam update ----
            t = 1  # we'll increment per batch; good enough for determinism
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                t += 1

    # ---- export weights ----
    # magic 0x434E4E31 ('CNN1'), d, FILTERS, KERNEL, C
    header = struct.pack("<5i", 0x434E4E31, d, FILTERS, KERNEL, C)
    # per-byte normalization
    norm = np.stack([mean, std], axis=1).astype("<f4").tobytes()   # d×2 float32
    # conv weights (F, K) row-major, biases (F,)
    conv_w = W_conv.astype("<f4").tobytes()
    conv_b = b_conv.astype("<f4").tobytes()
    # linear weights (F, C), biases (C,)
    lin_w  = W_lin.astype("<f4").tobytes()
    lin_b  = b_lin.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(header + norm + conv_w + conv_b + lin_w + lin_b)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0/1). */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 5 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + (long)d*2*4 + (long)F*K*4 + (long)F*4 + (long)F*C*4 + (long)C*4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *Wc   = std + d;                    // F*K
    const float *bc   = Wc + (long)F*K;             // F
    const float *Wl   = bc + F;                     // F*C
    const float *bl   = Wl + (long)F*C;             // C

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv = malloc(F * (d - K + 1) * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    int L = d - K + 1;   // 60

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // per-byte z-score
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *wf = Wc + f * K;
            for (int p = 0; p < L; p++) {
                float acc = bc[f];
                for (int kk = 0; kk < K; kk++) {
                    acc += xn[p + kk] * wf[kk];
                }
                conv[f * L + p] = acc > 0 ? acc : 0;
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int p = 0; p < L; p++) sum += conv[f * L + p];
            pool[f] = sum / L;
        }

        // linear head
        for (int c = 0; c < C; c++) {
            float acc = bl[c];
            for (int f = 0; f < F; f++) acc += pool[f] * Wl[f * C + c];
            logits[c] = acc;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```