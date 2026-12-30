```hypothesis
Family: label-cnn1d (tiny 1D CNN with 8 filters, kernel 5, ReLU, global max pooling, linear head).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a small convolutional layer can detect more efficiently than a linear model on per-sample z-scores. The model has ~100 parameters, trains fast, and inference is a few thousand FLOPs.
Failure: If dev accuracy does not exceed label-linear by at least 0.5 percentage points, the added complexity is not justified.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: per-position z-score normalization -> Conv1D(8 filters, kernel=5, stride=1, valid) -> ReLU
-> GlobalMaxPool -> Linear(2) -> softmax. Trained with Adam (lr=1e-3, L2=1e-4, batch=64).
Weights file: magic 0x434E4E31, d, C, F, K; float32 mean[d], std[d], conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
F = 8          # number of filters
K = 5          # kernel size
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # per-position normalization
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)  # (n, d)

    n = Z.shape[0]
    # initialize parameters
    # conv_w: (F, K)
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    # fc_w: (F, C)
    fc_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    # precompute sliding windows for all samples: (n, d-K+1, K)
    windows = np.lib.stride_tricks.sliding_window_view(Z, K, axis=1)  # (n, 60, 5)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z_win = windows[idx]          # (b, 60, 5)
            yy = y[idx]                   # (b,)

            # forward
            # conv: (b, 60, 5) @ (5, F) -> (b, 60, F)  (we have conv_w (F,5), so transpose)
            conv_out = z_win @ conv_w.T + conv_b        # (b, 60, F)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.max(axis=1)             # (b, F)
            logits = pool_out @ fc_w + fc_b             # (b, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = (probs / len(yy)).astype(np.float32)   # (b, C)

            # backward fc
            grad_fc_w = pool_out.T @ grad_logits + L2 * fc_w       # (F, C)
            grad_fc_b = grad_logits.sum(axis=0)                    # (C,)
            grad_pool = grad_logits @ fc_w.T                       # (b, F)

            # backward pool (max pooling)
            # find argmax positions
            argmax_pos = relu_out.argmax(axis=1)   # (b, F)
            grad_relu = np.zeros_like(relu_out)
            for b in range(len(yy)):
                for f in range(F):
                    grad_relu[b, argmax_pos[b, f], f] = grad_pool[b, f]

            # backward relu
            grad_conv = grad_relu * (conv_out > 0)

            # backward conv
            # grad_conv: (b, 60, F), z_win: (b, 60, 5)
            # grad_conv_w = sum_b sum_t grad_conv[b,t,f] * z_win[b,t,k]  -> (F, 5)
            grad_conv_w = np.zeros_like(conv_w)
            for f in range(F):
                grad_conv_w[f] = grad_conv[:, :, f].T @ z_win  # (5, b*60) @ (b*60, 5) -> (5,5)? Wait shape mismatch.
            # Let's do it properly with einsum or reshape.
            # grad_conv shape (b, 60, F), z_win shape (b, 60, 5)
            # We want (F, 5): sum over b and t of grad_conv[b,t,f] * z_win[b,t,k]
            # So: grad_conv_w[f,k] = sum_{b,t} grad_conv[b,t,f] * z_win[b,t,k]
            # This can be done as: (grad_conv.transpose(2,0,1) @ z_win.reshape(-1,5)). But careful.
            # Instead, reshape to 2D:
            bsz = grad_conv.shape[0]
            grad_conv_flat = grad_conv.reshape(-1, F)   # (b*60, F)
            z_win_flat = z_win.reshape(-1, K)           # (b*60, 5)
            grad_conv_w = grad_conv_flat.T @ z_win_flat  # (F, 5)
            grad_conv_w += L2 * conv_w
            grad_conv_b = grad_conv.sum(axis=(0,1))      # (F,)

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # magic, d, C, F, K
    header = struct.pack("<5i", MAGIC, d, C, F, K)
    # mean[d], std[d] as float32
    body = mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    # conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]
    body += conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    body += fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record is 64 bytes. Output is one byte class (0 or 1).
 * Weights format: magic 0x434E4E31, int32 d, C, F, K; float32 mean[d], std[d],
 * conv_w[F][K], conv_b[F], fc_w[F][C], fc_b[C]. All little-endian. */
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
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 5) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float norm_in[64];
    float conv_out[60];
    float pool_out[8];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            norm_in[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv + ReLU + global max pool per filter
        for (int f = 0; f < F; f++) {
            float max_val = -1e30f;
            for (int t = 0; t <= d - K; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    sum += norm_in[t + kk] * conv_w[f * K + kk];
                }
                if (sum > max_val) max_val = sum;
            }
            pool_out[f] = max_val > 0.0f ? max_val : 0.0f;
        }

        // linear layer
        float best_score = -1e30f;
        unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            float score = fc_b[c];
            for (int f = 0; f < F; f++) {
                score += pool_out[f] * fc_w[f * C + c];
            }
            if (score > best_score) {
                best_score = score;
                best_class = (unsigned char)c;
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```