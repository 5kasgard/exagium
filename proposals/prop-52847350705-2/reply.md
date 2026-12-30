```hypothesis
Family: label-cnn1d (1D CNN with per-position normalization, 16 filters of kernel 3, global max pooling, linear output).
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns; convolutions detect them better than per-position linear weights, and max pooling gives translation invariance for spike position.
Failure: Dev accuracy not above label-linear baseline, or inference cost per item significantly higher.
```
```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> conv1d(K=16, kernel=3, pad=1) -> ReLU -> global max pool -> linear(2).
Adam lr=1e-2, L2=1e-4, batch=64, epochs=50, seed=1. Deterministic, single thread.
Weights format: magic(0x434E4E31), d, K, kernel, C; float32 mean[d], std[d], conv_w[K][kernel], conv_b[K], linear_w[K][C], linear_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
K = 16
KERNEL = 3
LR = 1e-2
L2 = 1e-4
BATCH = 64
EPOCHS = 50
PAD = 1  # padding on each side to keep length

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
    assert d == 64 and KERNEL == 3 and C == 2

    rng = np.random.default_rng(SEED)

    # per-position normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (N, d)

    # He init for conv (ReLU), Xavier for linear
    conv_w = (rng.normal(0, math.sqrt(2.0 / (KERNEL)), (K, KERNEL))).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    linear_w = (rng.normal(0, math.sqrt(2.0 / K), (K, C))).astype(np.float32)
    linear_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, linear_w, linear_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = Xn.shape[0]

    # precompute padded view for convolution
    def conv_forward(x):  # x: (B, d)
        B = x.shape[0]
        # pad with zeros (mean=0 after normalization)
        xp = np.pad(x, ((0,0),(PAD,PAD)), mode='constant')
        # sliding window: (B, d, KERNEL)
        patches = np.lib.stride_tricks.sliding_window_view(xp, window_shape=KERNEL, axis=1)
        # (B, d, K) = (B, d, KERNEL) @ (K, KERNEL)^T
        out = patches @ conv_w.T + conv_b  # (B, d, K)
        return np.maximum(out, 0)  # ReLU

    def forward(x):
        h = conv_forward(x)          # (B, d, K)
        mp = h.max(axis=1)           # (B, K)
        logits = mp @ linear_w + linear_b  # (B, C)
        return h, mp, logits

    def loss_grad(logits, yb):
        B = logits.shape[0]
        # softmax cross-entropy gradient
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return (probs / B).astype(np.float32)  # dL/dlogits

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb, yb = Xn[idx], y[idx]
            h, mp, logits = forward(xb)
            g_logits = loss_grad(logits, yb)  # (B, C)

            # linear grads
            g_linear_w = mp.T @ g_logits + L2 * linear_w
            g_linear_b = g_logits.sum(axis=0)

            # max pool gradient: route gradient to max positions
            g_mp = g_logits @ linear_w.T  # (B, K)
            # h shape (B, d, K); find max indices per (B, K)
            max_idx = h.argmax(axis=1)  # (B, K)
            g_h = np.zeros_like(h)
            for b in range(h.shape[0]):
                for k in range(K):
                    g_h[b, max_idx[b, k], k] = g_mp[b, k]

            # conv grads
            # g_h: (B, d, K); patches: (B, d, KERNEL)
            xb_pad = np.pad(xb, ((0,0),(PAD,PAD)), mode='constant')
            patches = np.lib.stride_tricks.sliding_window_view(xb_pad, window_shape=KERNEL, axis=1)
            g_conv_w = np.einsum('bdk,bdj->kj', g_h, patches) + L2 * conv_w
            g_conv_b = g_h.sum(axis=(0,1))

            grads = [g_conv_w, g_conv_b, g_linear_w, g_linear_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, K, KERNEL, C)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            linear_w.astype("<f4").tobytes() +
            linear_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], kernel = hd[3], C = hd[4];
    if (d != 64 || kernel != 3 || C != 2 || K <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected_floats = 2L*d + (long)K*kernel + K + (long)K*C + C;
    if (nw != 20 + expected_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)K * kernel;
    const float *linear_w = conv_b + K;
    const float *linear_b = linear_w + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * d * K);
    float *max_pool = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // convolution with padding=1, ReLU, and simultaneous max pooling
        for (int f = 0; f < K; f++) max_pool[f] = -INFINITY;
        for (int p = 0; p < d; p++) {
            for (int f = 0; f < K; f++) {
                float sum = conv_b[f];
                for (int o = 0; o < kernel; o++) {
                    int idx = p + o - 1;
                    if (idx >= 0 && idx < d) sum += norm[idx] * conv_w[(long)f * kernel + o];
                }
                float val = sum > 0.0f ? sum : 0.0f;
                if (val > max_pool[f]) max_pool[f] = val;
            }
        }

        // linear layer
        for (int c = 0; c < C; c++) {
            float s = linear_b[c];
            for (int f = 0; f < K; f++) s += max_pool[f] * linear_w[(long)f * C + c];
            scores[c] = s;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```