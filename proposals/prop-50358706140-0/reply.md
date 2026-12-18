```hypothesis
Family: label-cnn1d (tiny 1D CNN with global max pooling).
Why: Anomalies are temporal patterns (spikes, level shifts, frequency changes) needing local context; a per-position linear model cannot detect them. A 5-tap 8-filter conv + max-pool captures these at ~3k MACs/item.
Failure signal: Dev accuracy ≤ label-linear (≈90%) or instructions/item > 2× linear.
```
```python
"""label-cnn1d: Tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1D(8 filters, kernel=5, pad=same) -> ReLU
-> GlobalMaxPool -> Dense(2). Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Deterministic (seed=1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  magic(0x434E4E31), d, C, K, F,
  mean[d], std[d],
  conv_W[F][K], conv_b[F],
  dense_W[F][C], dense_b[C]  (all float32).
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
K, F = 5, 8          # kernel size, num filters
PAD = K // 2         # same padding
MAGIC = 0x434E4E31   # 'CNN1'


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
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 2 and K == 5 and F == 8

    rng = np.random.default_rng(SEED)

    # Per-position normalization (z-score)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd           # (n, d)

    # Parameters
    # conv_W: (F, K), conv_b: (F,), dense_W: (F, C), dense_b: (C,)
    conv_W = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    dense_W = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    dense_b = np.zeros(C, np.float32)
    params = [conv_W, conv_b, dense_W, dense_b]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(Z):
        """Z: (B, d) -> logits (B, C)"""
        B = Z.shape[0]
        # Conv1D same padding: output (B, d, F)
        # We'll compute via im2col for simplicity (small sizes)
        # Pad Z
        Zp = np.pad(Z, ((0, 0), (PAD, PAD)), mode='constant')  # (B, d+2*pad)
        # im2col: (B, d, K)
        col = np.lib.stride_tricks.sliding_window_view(Zp, K, axis=1)  # (B, d, K)
        # Conv: (B, d, K) @ (K, F) -> (B, d, F)
        conv_out = np.einsum('bdk,kf->bdf', col, conv_W.T) + conv_b  # (B, d, F)
        h = np.maximum(conv_out, 0)                                 # ReLU
        # Global max pool over time: (B, F)
        pooled = h.max(axis=1)
        # Dense
        logits = pooled @ dense_W + dense_b
        return logits, h, pooled

    def backward(Z, y_batch, h, pooled):
        """Return grads for [conv_W, conv_b, dense_W, dense_b]"""
        B = Z.shape[0]
        # Softmax + CE grad
        logits = pooled @ dense_W + dense_b
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        grad_logits = probs / B                                     # (B, C)

        # Dense grads
        grad_dense_W = pooled.T @ grad_logits                       # (F, C)
        grad_dense_b = grad_logits.sum(axis=0)                      # (C,)

        # Pool grad: (B, F)
        grad_pooled = grad_logits @ dense_W.T

        # Max-pool backprop: route grad to max positions
        # h: (B, d, F), pooled: (B, F) = max over d
        # Find argmax per (B, F)
        # Since d=64, F=8, B<=64, we can loop
        grad_h = np.zeros_like(h)
        for b in range(B):
            for f in range(F):
                max_pos = np.argmax(h[b, :, f])
                grad_h[b, max_pos, f] = grad_pooled[b, f]

        # ReLU backprop
        grad_conv = grad_h * (h > 0)                                # (B, d, F)

        # Conv backprop: grad_conv (B, d, F) -> grad_conv_W (F, K), grad_conv_b (F,)
        # Zp: (B, d+2*pad), col: (B, d, K)
        Zp = np.pad(Z, ((0, 0), (PAD, PAD)), mode='constant')
        col = np.lib.stride_tricks.sliding_window_view(Zp, K, axis=1)  # (B, d, K)
        # grad_conv_W[f, k] = sum_{b,d} grad_conv[b, d, f] * col[b, d, k]
        grad_conv_W = np.einsum('bdf,bdk->fk', grad_conv, col)       # (F, K)
        grad_conv_b = grad_conv.sum(axis=(0, 1))                     # (F,)

        return [grad_conv_W, grad_conv_b, grad_dense_W, grad_dense_b]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Z_batch, y_batch = Xn[idx], y[idx]
            logits, h, pooled = forward(Z_batch)
            grads = backward(Z_batch, y_batch, h, pooled)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                # L2 weight decay (already in grad via manual addition? No, add here)
                if i in (0, 2):  # conv_W, dense_W
                    p -= LR * L2 * p

    # Pack weights
    # magic, d, C, K, F
    out = struct.pack("<5i", MAGIC, d, C, K, F)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += conv_W.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += dense_W.astype("<f4").tobytes()
    out += dense_b.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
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
    int d = hd[1], C = hd[2], K = hd[3], F = hd[4];
    if (d != 64 || C != 2 || K != 5 || F != 8) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int PAD = K / 2;
    long expected = 20L + (long)d * 4 * 2 + (long)F * K * 4 + (long)F * 4 + (long)F * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 5);
    const float *sd = mu + d;
    const float *conv_W = sd + d;                   // [F][K]
    const float *conv_b = conv_W + (long)F * K;     // [F]
    const float *dense_W = conv_b + F;              // [F][C]
    const float *dense_b = dense_W + (long)F * C;   // [C]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // Buffers
    float zn[64];          // normalized input
    float conv_out[64][8]; // [d][F]
    float pooled[8];       // [F]

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) {
            zn[j] = (xi[j] - mu[j]) / sd[j];
        }

        // Conv1D same padding (zero pad)
        for (int f = 0; f < F; f++) {
            const float *w = conv_W + (long)f * K;
            float b = conv_b[f];
            for (int j = 0; j < d; j++) {
                float acc = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j - PAD + kk;
                    if (idx >= 0 && idx < d) acc += zn[idx] * w[kk];
                }
                // ReLU
                conv_out[j][f] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // Global max pool over time
        for (int f = 0; f < F; f++) {
            float mx = conv_out[0][f];
            for (int j = 1; j < d; j++) if (conv_out[j][f] > mx) mx = conv_out[j][f];
            pooled[f] = mx;
        }

        // Dense
        float logits[2] = {dense_b[0], dense_b[1]};
        for (int f = 0; f < F; f++) {
            float pf = pooled[f];
            logits[0] += pf * dense_W[(long)f * C + 0];
            logits[1] += pf * dense_W[(long)f * C + 1];
        }

        // Argmax (first max wins)
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```