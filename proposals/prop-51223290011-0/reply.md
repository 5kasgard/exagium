```hypothesis
Family: label-conv1d (1D CNN with 4 filters of size 5, ReLU, global average pooling, linear).
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) that convolutions capture better than per-position linear models. The model is tiny (~162 params) so inference stays fast.
Failure: If dev accuracy does not exceed label-linear (unknown baseline) or if CPU cost per item increases significantly.
```

```python
"""label-conv1d: 1D CNN for anomaly detection on 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1d(1->4, kernel=5, pad=2) -> ReLU -> GlobalAvgPool -> Linear(4->2).
Exported weights: magic 0x434E5631, d, K, F, C; float32 mean[d], std[d], W_conv[F*K], b_conv[F], W_fc[F*C], b_fc[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
KERNEL_SIZE = 5
NUM_FILTERS = 4
PAD = KERNEL_SIZE // 2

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
    assert d == 64 and C == 2 and KERNEL_SIZE == 5 and NUM_FILTERS == 4

    rng = np.random.default_rng(SEED)

    # per-position normalization
    mean = X.mean(axis=0, dtype=np.float64)
    std = X.std(axis=0, dtype=np.float64)
    std[std == 0] = 1.0
    X_norm = ((X - mean) / std).astype(np.float32)  # (n, d)

    # parameters
    fan_in_conv = KERNEL_SIZE  # in_channels=1
    W_conv = rng.normal(0, math.sqrt(2.0 / fan_in_conv), (NUM_FILTERS, KERNEL_SIZE)).astype(np.float32)
    b_conv = np.zeros(NUM_FILTERS, np.float32)
    fan_in_fc = NUM_FILTERS
    W_fc = rng.normal(0, math.sqrt(2.0 / fan_in_fc), (NUM_FILTERS, C)).astype(np.float32)
    b_fc = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_fc, b_fc]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X_norm.shape[0]
    total_steps = 0
    max_steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n)) * math.ceil(n / BATCH)

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]  # (B, d)
            yy = y[idx]

            # forward
            B = x.shape[0]
            # pad
            x_pad = np.pad(x, ((0,0),(PAD,PAD)), mode='constant')  # (B, d+2*pad)
            # sliding windows: (B, d, K)
            windows = np.lib.stride_tricks.sliding_window_view(x_pad, KERNEL_SIZE, axis=1)
            windows_flat = windows.reshape(-1, KERNEL_SIZE)  # (B*d, K)
            conv_flat = windows_flat @ W_conv.T + b_conv  # (B*d, F)
            conv = conv_flat.reshape(B, d, NUM_FILTERS)
            relu = np.maximum(conv, 0)
            pooled = relu.mean(axis=1)  # (B, F)
            logits = pooled @ W_fc.T + b_fc  # (B, C)

            # loss gradient (softmax cross-entropy)
            max_logit = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logit)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dlogits = (probs / B).astype(np.float32)  # (B, C)

            # backward
            dW_fc = dlogits.T @ pooled + L2 * W_fc
            db_fc = dlogits.sum(axis=0) + L2 * b_fc
            dpooled = dlogits @ W_fc  # (B, F)
            drelu = dpooled[:, None, :] / d  # (B, d, F)
            dconv = drelu * (conv > 0)
            dconv_flat = dconv.reshape(-1, NUM_FILTERS)  # (B*d, F)
            dW_conv = dconv_flat.T @ windows_flat + L2 * W_conv
            db_conv = dconv_flat.sum(axis=0) + L2 * b_conv

            grads = [dW_conv, db_conv, dW_fc, db_fc]
            total_steps += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** total_steps)
                v_hat = v / (1 - 0.999 ** total_steps)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434E5631  # 'CNV1'
    header = struct.pack("<5i", magic, d, KERNEL_SIZE, NUM_FILTERS, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        W_conv.astype("<f4").tobytes() +
        b_conv.astype("<f4").tobytes() +
        W_fc.astype("<f4").tobytes() +
        b_fc.astype("<f4").tobytes()
    )
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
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
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], F = hd[3], C = hd[4];
    if (d != 64 || K != 5 || F != 4 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    int PAD = K / 2;
    size_t expected = 20
        + (size_t)d * 4 * 2                     // mean, std
        + (size_t)F * K * 4                     // W_conv
        + (size_t)F * 4                         // b_conv
        + (size_t)F * C * 4                     // W_fc
        + (size_t)C * 4;                        // b_fc
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + F * K;
    const float *W_fc = b_conv + F;
    const float *b_fc = W_fc + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float norm[64];
    float acc[4];  // pooled sums

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            norm[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv + relu + accumulate for global avg pool
        for (int f = 0; f < F; f++) acc[f] = 0.0f;
        for (int j = 0; j < d; j++) {
            for (int f = 0; f < F; f++) {
                float sum = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int p = j + kk - PAD;
                    float val = (p >= 0 && p < d) ? norm[p] : 0.0f;
                    sum += val * W_conv[f * K + kk];
                }
                if (sum > 0.0f) acc[f] += sum;
            }
        }
        // average pooling
        for (int f = 0; f < F; f++) acc[f] /= d;

        // linear
        float logits[2] = {b_fc[0], b_fc[1]};
        for (int f = 0; f < F; f++) {
            logits[0] += acc[f] * W_fc[f * C + 0];
            logits[1] += acc[f] * W_fc[f * C + 1];
        }

        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```