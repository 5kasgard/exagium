```hypothesis
Family: label-tconv1d (1D temporal CNN with weight sharing, ReLU, global max-pooling, linear head).
Why: Anomalies (spikes, level shifts, frequency changes) are translation-invariant temporal patterns. A small shared-kernel CNN detects them more efficiently than position-wise MLPs (label-mlp16) or linear per-byte models (label-linear). K=8 kernels of width 5 give 2560 multiply-adds/item — similar cost to label-linear but with temporal receptive fields.
Failure signal: Dev accuracy ≤ label-linear (≈0.85) or instructions/item > 2× label-linear.
```

```python
"""label-tconv1d: 1D temporal CNN (shared kernels) + global max-pool + linear head.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports: magic 0x54434E31, d, K, W, C; float32 mean[d], std[d]; float32 kern[K][W]; float32 kbias[K];
         float32 W2[K][C]; float32 b2[C]. All little-endian."""
import json, math, struct, sys

import numpy as np

K = 8          # number of kernels
W = 5          # kernel width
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

    # Per-position standardization (like label-linear)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd  # (n, d)

    # Initialize kernels (He init for ReLU)
    kern = (rng.normal(0, math.sqrt(2.0 / W), size=(K, W)).astype(np.float32))
    kbias = np.zeros(K, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / K), size=(K, C)).astype(np.float32))
    b2 = np.zeros(C, np.float32)

    params = [kern, kbias, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    n = Xn.shape[0]
    steps_per_epoch = math.ceil(n / BATCH)
    max_steps = min(MAX_EPOCHS * steps_per_epoch, math.ceil(SAMPLES / BATCH))
    t = 0

    def forward_batch(xb):  # xb: (b, d)
        b = xb.shape[0]
        # Conv1d valid: (b, d-W+1, K)
        conv_out = np.zeros((b, d - W + 1, K), np.float32)
        for k in range(K):
            for i in range(W):
                conv_out[:, :, k] += xb[:, i:i + d - W + 1] * kern[k, i]
            conv_out[:, :, k] += kbias[k]
        # ReLU
        np.maximum(conv_out, 0, out=conv_out)
        # Global max pool over time -> (b, K)
        pooled = conv_out.max(axis=1)
        # Linear
        logits = pooled @ W2 + b2
        return logits, pooled

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(max_steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]
            logits, pooled = forward_batch(xb)
            g = softmax_grad(logits, yb)                     # (b, C)
            gW2 = pooled.T @ g                               # (K, C)
            gb2 = g.sum(axis=0)                              # (C,)
            g_pooled = g @ W2.T                              # (b, K)
            # Backprop through max-pool + ReLU
            # Find argmax positions for each batch item and kernel
            conv_out = np.zeros((len(idx), d - W + 1, K), np.float32)
            for k in range(K):
                for i in range(W):
                    conv_out[:, :, k] += xb[:, i:i + d - W + 1] * kern[k, i]
                conv_out[:, :, k] += kbias[k]
            relu_mask = (conv_out > 0).astype(np.float32)
            # Max-pool gradient routing
            max_pos = conv_out.argmax(axis=1)                # (b, K)
            g_conv = np.zeros_like(conv_out)
            for b_idx in range(len(idx)):
                for k in range(K):
                    g_conv[b_idx, max_pos[b_idx, k], k] = g_pooled[b_idx, k]
            g_conv *= relu_mask
            # Kernel gradients
            g_kern = np.zeros_like(kern)
            g_kbias = np.zeros_like(kbias)
            for k in range(K):
                for i in range(W):
                    g_kern[k, i] = np.sum(xb[:, i:i + d - W + 1] * g_conv[:, :, k])
                g_kbias[k] = g_conv[:, :, k].sum()
            g_kern += L2 * kern

            grads = [g_kern, g_kbias, gW2 + L2 * W2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export
    magic = 0x54434E31  # 'T' 'C' 'N' '1'
    header = struct.pack("<5i", magic, d, K, W, C)
    body = (mu.astype("<f4").tobytes() +
            sd.astype("<f4").tobytes() +
            kern.astype("<f4").tobytes() +
            kbias.astype("<f4").tobytes() +
            W2.astype("<f4").tobytes() +
            b2.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-tconv1d inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d=64). Output: 1 byte class (0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x54434E31, d, K, W, C
 *   float32 mean[d], std[d]
 *   float32 kern[K][W], kbias[K]
 *   float32 W2[K][C], b2[C] */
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
    int d = hd[1], K = hd[2], W = hd[3], C = hd[3]; /* C is hd[4] actually */
    C = hd[4];
    if (C < 1 || C > 256 || K < 1 || W < 1 || d < W) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 20
        + (size_t)d * 4 * 2          /* mean, std */
        + (size_t)K * W * 4          /* kern */
        + (size_t)K * 4              /* kbias */
        + (size_t)K * C * 4          /* W2 */
        + (size_t)C * 4;             /* b2 */
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *kern = std + d;
    const float *kbias = kern + (size_t)K * W;
    const float *W2 = kbias + K;
    const float *b2 = W2 + (size_t)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv = malloc((d - W + 1) * K * sizeof(float));
    float *pooled = malloc(K * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Standardize
        for (int j = 0; j < d; j++)
            xn[j] = (xi[j] - mean[j]) / std[j];

        // Conv1d valid + ReLU
        int T = d - W + 1;
        for (int tk = 0; tk < K; tk++) {
            float maxv = -1e30f;
            for (int t = 0; t < T; t++) {
                float sum = kbias[tk];
                for (int w = 0; w < W; w++)
                    sum += xn[t + w] * kern[tk * W + w];
                if (sum < 0) sum = 0;
                if (sum > maxv) maxv = sum;
            }
            pooled[tk] = maxv;
        }

        // Linear head
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int tk = 0; tk < K; tk++)
                sum += pooled[tk] * W2[tk * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```