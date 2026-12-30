```hypothesis
The anomaly task exhibits local temporal patterns (spikes, frequency shifts) that a per-position linear model cannot capture. A tiny 1D CNN (8 filters, kernel 3) adds only ~1.5k multiply-adds per item but can detect these patterns. If dev accuracy does not exceed label-linear by ≥1%, the added complexity is not justified.
```
```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> conv1d(8 filters, kernel=3, pad=same) -> ReLU -> global avg pool -> linear(2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic (seed=1)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
NUM_FILTERS, KERNEL_SIZE = 8, 3
PAD = KERNEL_SIZE // 2
MAGIC = 0x434E4E31  # 'CNN1'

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
    assert d == 64
    C = card["classes"]
    assert C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # per-position normalization
    mean = X_bytes.mean(axis=0).astype(np.float32)
    std = X_bytes.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X = (X_bytes.astype(np.float32) - mean) / std  # (n, d)

    rng = np.random.default_rng(SEED)
    # conv weights: (num_filters, kernel_size)
    conv_W = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE)) * math.sqrt(6.0 / KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    # linear weights: (num_filters, C)
    linear_W = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * math.sqrt(6.0 / NUM_FILTERS)).astype(np.float32)
    linear_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, linear_W, linear_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(Xb):
        # Xb: (B, d)
        B = Xb.shape[0]
        # pad
        Xp = np.pad(Xb, ((0,0),(PAD,PAD)), mode='constant')  # (B, d+2*pad)
        # sliding windows
        windows = np.lib.stride_tricks.sliding_window_view(Xp, window_shape=KERNEL_SIZE, axis=1)  # (B, d, KERNEL_SIZE)
        # conv
        conv_out = np.einsum('bdk,fk->bdf', windows, conv_W) + conv_b  # (B, d, F)
        # ReLU
        h = np.maximum(conv_out, 0)
        # global avg pool
        pool = h.mean(axis=1)  # (B, F)
        # linear
        logits = pool @ linear_W + linear_b  # (B, C)
        return Xp, windows, conv_out, h, pool, logits

    def loss_grad(logits, yb):
        # softmax cross-entropy gradient
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return (probs / B).astype(np.float32)  # dlogits

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            Xb, yb = X[idx], y[idx]
            B = Xb.shape[0]

            # forward
            Xp, windows, conv_out, h, pool, logits = forward(Xb)
            dlogits = loss_grad(logits, yb)

            # backward linear
            dlinear_W = pool.T @ dlogits + L2 * linear_W
            dlinear_b = dlogits.sum(axis=0)
            dpool = dlogits @ linear_W.T  # (B, F)

            # backward pool (avg)
            dh = dpool[:, None, :] / d  # (B, 1, F) -> broadcast to (B, d, F)

            # backward ReLU
            dh[conv_out <= 0] = 0

            # backward conv
            dconv_b = dh.sum(axis=(0,1))
            dconv_W = np.einsum('bdf,bdk->fk', dh, windows) + L2 * conv_W

            # backward input (not needed for parameters, but would go to normalization if it were learned)
            # we don't need dXb because mean/std are fixed.

            grads = [dconv_W, dconv_b, dlinear_W, dlinear_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # magic, d, num_filters, kernel_size, C
    header = struct.pack("<5i", MAGIC, d, NUM_FILTERS, KERNEL_SIZE, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_W.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        linear_W.astype("<f4").tobytes() +
        linear_b.astype("<f4").tobytes()
    )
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + (size_t)(d*2 + F*K + F + F*C + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *ptr = (const float *)(hd + 5);
    const float *mean = ptr; ptr += d;
    const float *std  = ptr; ptr += d;
    const float *conv_W = ptr; ptr += F * K;
    const float *conv_b = ptr; ptr += F;
    const float *linear_W = ptr; ptr += F * C;
    const float *linear_b = ptr;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *padded = malloc((d + 2) * sizeof(float));   // d+2*pad, pad=1
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize and pad
        padded[0] = 0.0f;
        for (int j = 0; j < d; j++) {
            padded[j+1] = (xi[j] - mean[j]) / std[j];
        }
        padded[d+1] = 0.0f;

        // conv1d (pad=same, kernel=3)
        for (int f = 0; f < F; f++) {
            const float *w = conv_W + f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                sum += padded[t]   * w[0];
                sum += padded[t+1] * w[1];
                sum += padded[t+2] * w[2];
                conv_out[t * F + f] = sum > 0 ? sum : 0; // ReLU
            }
        }

        // global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[t * F + f];
            pool[f] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = linear_b[c];
            for (int f = 0; f < F; f++) sum += pool[f] * linear_W[f * C + c];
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