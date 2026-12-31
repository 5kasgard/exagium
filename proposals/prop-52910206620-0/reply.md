```hypothesis
Family: label-cnn1d (1D CNN on per-position z-scored bytes)
Why: The anomalies (spike, level shift, frequency change) are temporal patterns that a linear model on individual samples cannot fully capture. A 1D CNN with kernel size 3 can detect local edges, spikes, and frequency changes via max pooling over time. It adds minimal parameters (F*3 conv weights) and inference cost (O(d*K*F)) while being expressive.
Failure: If dev accuracy does not exceed label-linear by at least 0.5% (absolute), or if inference cost per item exceeds 2x label-linear.
```
```python
"""label-cnn1d: 1D CNN on per-position z-scored bytes for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1D(kernel=3, in_ch=1, out_ch=F) -> ReLU -> GlobalMaxPool -> Linear(C=2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic seed=1.
Weights format: magic 0x434E4E31, int32 d,F,C,K; float32 mean[d], std[d], conv_w[F][K], conv_b[F], lin_w[F][C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

F = 16          # number of filters
K = 3           # kernel size
C = 2           # classes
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
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Per-position z-scoring on full training set
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = (X.astype(np.float32) - mu) / sd  # (n, d)

    # Initialize parameters
    rng = np.random.default_rng(SEED)
    # He init for conv (fan_in = K*1)
    conv_w = (rng.normal(0, math.sqrt(2.0 / (K * 1)), (F, K)).astype(np.float32))
    conv_b = np.zeros(F, np.float32)
    # Xavier for linear (fan_in = F)
    lin_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C)).astype(np.float32))
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Precompute sliding windows view for speed
    from numpy.lib.stride_tricks import sliding_window_view
    Z_win = sliding_window_view(Z, window_shape=K, axis=1)  # (n, d-K+1, K)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_win = Z_win[idx]          # (B, 62, K)
            yy = y[idx]
            B = len(yy)

            # Forward
            conv_out = x_win @ conv_w.T + conv_b          # (B, 62, F)
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.max(axis=1)               # (B, F)
            logits = pool_out @ lin_w + lin_b             # (B, C)

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            dlogits = probs / B                           # (B, C)

            # Linear gradients
            dlin_w = pool_out.T @ dlogits + L2 * lin_w
            dlin_b = dlogits.sum(axis=0)
            dpool = dlogits @ lin_w.T                     # (B, F)

            # Max-pool gradient routing (first max)
            max_idx = relu_out.argmax(axis=1)             # (B, F)
            mask = np.zeros_like(relu_out)
            for b in range(B):
                for f in range(F):
                    mask[b, max_idx[b, f], f] = 1.0
    drelu = dpool[:, None, :] * mask                     # (B, 62, F)

            # ReLU gradient
            dconv = drelu * (conv_out > 0)                # (B, 62, F)

            # Conv gradients
            dconv_b = dconv.sum(axis=(0, 1))
            dconv_w = np.einsum('bpf,bpk->fk', dconv, x_win) + L2 * conv_w
            dx_win = dconv @ conv_w                       # (B, 62, K)

            # Accumulate gradients back to input windows (overlapping)
            dx = np.zeros_like(Z[idx])
            for k in range(K):
                dx[:, k:k + dx_win.shape[1]] += dx_win[:, :, k]

            grads = [dconv_w, dconv_b, dlin_w, dlin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x434E4E31  # 'CNN1'
    hdr = struct.pack("<5i", magic, d, F, C, K)
    body = (mu.tobytes() + sd.tobytes() +
            conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() + lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(hdr + body)


if __name__ == "__main__":
    main()
```
```c
/* label-cnn1d infer: ./infer weights.bin in.rec N
 * Input record: d bytes (quantized samples). Output: one byte class index.
 * Weights: magic 0x434E4E31, int32 d,F,C,K; float32 mean[d], std[d], conv_w[F][K], conv_b[F], lin_w[F][C], lin_b[C].
 * Inference: z-score -> Conv1D(K,1->F) -> ReLU -> GlobalMaxPool -> Linear -> argmax. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3], K = hd[4];
    if (d <= 0 || F <= 0 || C <= 0 || K <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *lin_w  = conv_b + F;
    const float *lin_b  = lin_w  + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *conv_out = malloc(sizeof(float) * (d - K + 1) * F);
    float *pool_out = malloc(sizeof(float) * F);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) / std[j];

        // Conv1D + ReLU
        int out_len = d - K + 1;
        for (int f = 0; f < F; f++) {
            float maxv = -1e30f;
            for (int p = 0; p < out_len; p++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    acc += z[p + kk] * conv_w[(long)f * K + kk];
                }
                float relu = acc > 0.0f ? acc : 0.0f;
                if (relu > maxv) maxv = relu;
            }
            pool_out[f] = maxv;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float acc = lin_b[c];
            for (int f = 0; f < F; f++) acc += pool_out[f] * lin_w[(long)f * C + c];
            scores[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```