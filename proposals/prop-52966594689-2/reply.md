```hypothesis
Family: label-cnn1d (1D convolution + global average pooling + linear).
Why: The data are 64-sample quantized sinusoids; anomalies are local (spike), step-like (level shift), or spectral (frequency change). A small 1D CNN with kernel size 3 can detect spikes and frequency shifts, while global pooling captures level shifts. This should beat a linear model on accuracy with minimal CPU overhead (≈3k MACs/item).
Failure: If dev accuracy ≤ label-linear or instructions/item > 2× label-linear, the hypothesis fails.
```

```python
"""label-cnn1d: 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score → Conv1d(F=16, K=3, padding=1) → ReLU → GlobalAvgPool → Linear(2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=30, deterministic seed=1."""
import json, math, struct, sys

import numpy as np

F, K, SEED = 16, 3, 1
LR, L2, BATCH, EPOCHS = 3e-3, 1e-4, 64, 30


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # per-position normalization on all training data
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd  # (n, d)

    rng = np.random.default_rng(SEED)
    # Conv weights: (F, K)
    Wc = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    bc = np.zeros(F, np.float32)
    # Linear weights: (F, C)
    Wl = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    bl = np.zeros(C, np.float32)

    params = [Wc, bc, Wl, bl]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(x):
        # x: (batch, d)
        x_pad = np.pad(x, ((0, 0), (1, 1)), mode='constant')  # (batch, d+2)
        # sliding windows: (batch, d, K)
        windows = np.lib.stride_tricks.sliding_window_view(x_pad, K, axis=1)
        conv = windows @ Wc.T + bc  # (batch, d, F)
        relu = np.maximum(conv, 0)
        pooled = relu.mean(axis=1)  # (batch, F)
        logits = pooled @ Wl + bl   # (batch, C)
        return logits, pooled, relu, windows

    def backward(logits, y_batch, pooled, relu, windows, batch_size):
        # softmax cross-entropy gradient
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(batch_size), y_batch] -= 1.0
        grad_logits = probs / batch_size  # (batch, C)

        # linear grads
        grad_Wl = pooled.T @ grad_logits + L2 * Wl
        grad_bl = grad_logits.sum(axis=0)

        # pool grad
        grad_pooled = grad_logits @ Wl.T  # (batch, F)
        grad_relu = grad_pooled[:, None, :] / d  # (batch, 1, F) broadcast to (batch, d, F)
        grad_relu = grad_relu * (relu > 0)  # ReLU grad

        # conv grads
        grad_Wc = np.einsum('bij,bik->jk', windows, grad_relu) + L2 * Wc
        grad_bc = grad_relu.sum(axis=(0, 1))

        return [grad_Wc, grad_bc, grad_Wl, grad_bl]

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]
            bs = len(yb)
            logits, pooled, relu, windows = forward(xb)
            grads = backward(logits, yb, pooled, relu, windows, bs)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, F, K, C; then mu, sd, Wc, bc, Wl, bl (all float32 little-endian)
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, F, K, C)
    body = (mu.astype("<f4").tobytes() +
            sd.astype("<f4").tobytes() +
            Wc.astype("<f4").tobytes() +
            bc.astype("<f4").tobytes() +
            Wl.astype("<f4").tobytes() +
            bl.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *Wc = sd + d;
    const float *bc = Wc + (long)F * K;
    const float *Wl = bc + F;
    const float *bl = Wl + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64], conv[64][16], pool[16], logits[2];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];

        // conv1d with padding=1
        for (int f = 0; f < F; f++) {
            const float *w = Wc + f * K;
            float b = bc[f];
            for (int j = 0; j < d; j++) {
                float sum = b;
                // kernel indices: j-1, j, j+1
                if (j > 0) sum += xn[j - 1] * w[0];
                sum += xn[j] * w[1];
                if (j + 1 < d) sum += xn[j + 1] * w[2];
                conv[j][f] = sum > 0.0f ? sum : 0.0f; // ReLU
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += conv[j][f];
            pool[f] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = bl[c];
            for (int f = 0; f < F; f++) sum += pool[f] * Wl[f * C + c];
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