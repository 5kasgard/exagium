```hypothesis
Family: label-conv1d (tiny 1D CNN with weight sharing). The task is 1D anomaly detection on 64-sample quantized sinusoids; anomalies (spikes, level shifts, frequency changes) are local temporal patterns that a linear per-position model cannot capture efficiently. A 2-layer CNN (16 ch, kernel 5, global pool) has ~1K params vs 32K for label-linear, shares weights across time to detect translation-invariant anomalies, and runs in ~15k MACs/item. Expected: >1-2% accuracy gain over linear at lower CPU cost. Failure: dev accuracy ≤ label-linear.
```

```python
"""label-conv1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1d(16, k=5, pad=2) -> ReLU -> GlobalAvgPool -> Linear(2).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=50. Deterministic (seed=1). Exports weights + per-pos stats."""
import json, math, struct, sys

import numpy as np

C_OUT, KERNEL, LR, L2, BATCH, EPOCHS, SEED = 16, 5, 1e-3, 1e-4, 64, 50, 1
PAD = KERNEL // 2
MAGIC = 0x434E5631  # "CNV1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_bytes.shape[1]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Per-position normalization (like label-linear)
    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_norm = (X - mean) / std  # (N, 64)

    # Init weights
    W_conv = rng.normal(0, math.sqrt(2.0 / KERNEL), (C_OUT, KERNEL)).astype(np.float32)
    b_conv = np.zeros(C_OUT, np.float32)
    W_fc = rng.normal(0, math.sqrt(2.0 / C_OUT), (C_OUT, C)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    N = X_norm.shape[0]
    steps_per_epoch = math.ceil(N / BATCH)
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]          # (B, 64)
            yy = y[idx]              # (B,)
            B = x.shape[0]

            # Pad: (B, 64+4)
            x_pad = np.pad(x, ((0,0), (PAD, PAD)), mode='constant')
            # Im2col: (B, 64, 5)
            windows = np.lib.stride_tricks.sliding_window_view(x_pad, KERNEL, axis=1)

            # Forward
            conv = windows @ W_conv.T + b_conv          # (B, 64, C_OUT)
            relu = np.maximum(conv, 0)
            pool = relu.mean(axis=1)                    # (B, C_OUT)
            logits = pool @ W_fc + b_fc                 # (B, C)

            # Softmax + CE grad
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dlogits = probs / B                         # (B, C)

            # Backward
            dW_fc = pool.T @ dlogits                    # (C_OUT, C)
            db_fc = dlogits.sum(axis=0)                 # (C,)
            dpool = dlogits @ W_fc.T                    # (B, C_OUT)

            # dpool -> drelu (broadcast over time, divide by 64)
            drelu = (dpool[:, None, :] / 64.0) * (conv > 0)  # (B, 64, C_OUT)

            dW_conv = np.einsum('btc,btk->ck', drelu, windows)  # (C_OUT, 5)
            db_conv = drelu.sum(axis=(0,1))             # (C_OUT,)

            dwindows = drelu @ W_conv                   # (B, 64, 5)
            # dx_pad from dwindows (overlap-add)
            dx_pad = np.zeros_like(x_pad)
            for k in range(KERNEL):
                dx_pad[:, k:k+64] += dwindows[:, :, k]
            dx = dx_pad[:, PAD:PAD+64]                  # (B, 64) - not used further

            grads = [dW_conv, db_conv, dW_fc, db_fc]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                gr += L2 * p
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, C, C_OUT, KERNEL, mean[64], std[64], W_conv, b_conv, W_fc, b_fc
    out = struct.pack("<5i", MAGIC, d, C, C_OUT, KERNEL)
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
 * 1D CNN: per-pos z-score -> Conv1d(16,k=5,pad=2) -> ReLU -> GlobalAvgPool -> Linear(2) -> argmax.
 * Weights format: magic(0x434E5631), d, C, C_OUT, KERNEL, mean[d], std[d], W_conv[C_OUT*KERNEL], b_conv[C_OUT], W_fc[C_OUT*C], b_fc[C]. */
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
    uint8_t *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], C_OUT = hd[3], KERNEL = hd[4];
    int PAD = KERNEL / 2;
    if (d != 64 || C != 2 || C_OUT != 16 || KERNEL != 5) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 20 + (size_t)d*4*2 + (size_t)C_OUT*KERNEL*4 + (size_t)C_OUT*4 + (size_t)C_OUT*C*4 + (size_t)C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    float *mean = (float *)(wb + 20);
    float *std  = mean + d;
    float *W_conv = std + d;
    float *b_conv = W_conv + (size_t)C_OUT * KERNEL;
    float *W_fc = b_conv + C_OUT;
    float *b_fc = W_fc + (size_t)C_OUT * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(d * sizeof(float));
    float *conv_out = malloc((d + 2*PAD) * C_OUT * sizeof(float)); // padded conv output
    float *pool = malloc(C_OUT * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Per-position normalize
        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // Pad input (zeros = 0 in normalized space)
        float x_pad[64 + 4];
        memset(x_pad, 0, PAD * sizeof(float));
        memcpy(x_pad + PAD, x_norm, d * sizeof(float));
        memset(x_pad + PAD + d, 0, PAD * sizeof(float));

        // Conv1d: for each output channel, each position
        for (int c = 0; c < C_OUT; c++) {
            const float *Wc = W_conv + c * KERNEL;
            float bc = b_conv[c];
            for (int t = 0; t < d; t++) {
                float acc = bc;
                for (int k = 0; k < KERNEL; k++) {
                    acc += x_pad[t + k] * Wc[k];
                }
                conv_out[c * (d + 2*PAD) + t + PAD] = acc; // store at padded position for simplicity
            }
        }

        // ReLU + GlobalAvgPool (over valid positions 0..d-1 in conv_out)
        for (int c = 0; c < C_OUT; c++) {
            float sum = 0.0f;
            float *ch_out = conv_out + c * (d + 2*PAD) + PAD; // point to t=0
            for (int t = 0; t < d; t++) {
                float v = ch_out[t];
                if (v > 0.0f) sum += v;
            }
            pool[c] = sum / d;
        }

        // Linear
        for (int cl = 0; cl < C; cl++) {
            float acc = b_fc[cl];
            for (int c = 0; c < C_OUT; c++) {
                acc += pool[c] * W_fc[c * C + cl];
            }
            logits[cl] = acc;
        }

        // Argmax (first max wins)
        unsigned char best = 0;
        for (int cl = 1; cl < C; cl++) {
            if (logits[cl] > logits[best]) best = (unsigned char)cl;
        }
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```