```hypothesis
Family: label-conv1d (1D CNN for temporal anomaly detection). The anomalies (spikes, level shifts, frequency changes) are local temporal patterns that 1D convolutions capture far better than per-byte linear models. A tiny CNN (8 filters, kernel 7, ReLU, global avg pool, linear) has ~100 params, trains in seconds, and at inference costs ~64*7*8 ≈ 3.5k FLOPs — still microseconds. If dev accuracy doesn't beat label-linear by ≥2 pp, the temporal inductive bias isn't helping here.
```
```python
"""label-conv1d: 1D CNN for fixed-size byte sequences (anomaly detection).
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1D(8 filters, kernel=7, padding=3) -> ReLU -> GlobalAvgPool -> Linear(2)
Exports: magic(0x434F4E31), d, C, K, F; float32 mean[d], std[d], W_conv[F][K], b_conv[F], W_fc[F][C], b_fc[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
F, K = 8, 7          # filters, kernel size (odd)
PAD = K // 2
C = 2                # binary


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
    assert d == 64 and card["classes"] == 2

    rng = np.random.default_rng(SEED)

    # per-position z-score
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xz = (Xf - mean) / std                      # (n, d)

    # init conv weights
    W_conv = (rng.normal(0, math.sqrt(2.0 / (K * 1)), (F, K)).astype(np.float32)  # He init for ReLU
    b_conv = np.zeros(F, np.float32)
    W_fc = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xz.shape[0]
    steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xz[idx]                     # (b, d)
            yy = y[idx]

            # forward: conv1d with padding
            b = x.shape[0]
            x_pad = np.pad(x, ((0, 0), (PAD, PAD)), mode='constant')  # (b, d+2*pad)
            # im2col
            cols = np.lib.stride_tricks.sliding_window_view(x_pad, K, axis=1)  # (b, d, K)
            # conv: (b, d, K) @ (F, K)^T -> (b, d, F)
            h = np.einsum('bdk,fk->bdf', cols, W_conv) + b_conv
            h = np.maximum(h, 0)            # ReLU
            # global avg pool
            pooled = h.mean(axis=1)         # (b, F)
            logits = pooled @ W_fc + b_fc   # (b, C)

            # softmax + grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            probs /= b

            # backprop
            d_logits = probs.astype(np.float32)                     # (b, C)
            d_W_fc = pooled.T @ d_logits + L2 * W_fc                # (F, C)
            d_b_fc = d_logits.sum(axis=0)                           # (C,)
            d_pooled = d_logits @ W_fc.T                            # (b, F)
            d_h = d_pooled[:, :, None] / d                          # (b, F, 1) -> broadcast to (b, d, F)
            d_h = d_h * (h > 0)                                     # ReLU grad
            # d_W_conv: (F, K) = sum_b sum_d d_h[b,d,f] * cols[b,d,k]
            d_W_conv = np.einsum('bdf,bdk->fk', d_h, cols) + L2 * W_conv
            d_b_conv = d_h.sum(axis=(0, 1))

            grads = [d_W_conv, d_b_conv, d_W_fc, d_b_fc]

            # Adam update
            t = 1  # simplified: fixed step per batch
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export weights
    # magic, d, C, K, F
    out = struct.pack("<5i", 0x434F4E31, d, C, K, F)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W_conv.astype("<f4").tobytes()
    out += b_conv.astype("<f4").tobytes()
    out += W_fc.astype("<f4").tobytes()
    out += b_fc.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input: d bytes (d=64). Output: 1 byte class (0 or 1).
 * Weights format: magic(0x434F4E31), d, C, K, F; float32 mean[d], std[d],
 *   W_conv[F][K], b_conv[F], W_fc[F][C], b_fc[C] (all little-endian). */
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
    if (nw < 20 || hd[0] != 0x434F4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3], F = hd[4];
    if (C != 2 || K % 2 == 0 || K > d || F < 1 || F > 64) { fprintf(stderr, "bad weights params\n"); return 3; }
    int PAD = K / 2;
    size_t expected = 20 + (size_t)d * 4 * 2 + (size_t)F * K * 4 + (size_t)F * 4 + (size_t)F * C * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (size_t)F * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *xz = malloc(sizeof(float) * d);
    float *h = malloc(sizeof(float) * d * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score
        for (int j = 0; j < d; j++) {
            xz[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv1d with padding (valid conv on padded input)
        for (int f = 0; f < F; f++) {
            const float *wf = W_conv + f * K;
            float bf = b_conv[f];
            for (int j = 0; j < d; j++) {
                float acc = bf;
                for (int kk = 0; kk < K; kk++) {
                    int idx = j + kk - PAD;
                    float val = (idx >= 0 && idx < d) ? xz[idx] : 0.0f;
                    acc += val * wf[kk];
                }
                h[j * F + f] = acc > 0.0f ? acc : 0.0f;  // ReLU
            }
        }

        // global average pool
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += h[j * F + f];
            pooled[f] = sum / d;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = b_fc[c];
            for (int f = 0; f < F; f++) acc += pooled[f] * W_fc[f * C + c];
            logits[c] = acc;
        }

        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(xz); free(h); free(pooled); free(logits);
    if (x) free(x);
    return 0;
}
```