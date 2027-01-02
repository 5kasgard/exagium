```hypothesis
Family: label-conv1d (shallow 1D CNN with global max pooling).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that a convolutional layer can detect translation-invariantly. The linear baseline treats each sample independently, missing temporal structure. A small CNN (16 filters, kernel 5) adds minimal compute (~2.4k multiply-adds/item) while capturing these patterns.
Failure signal: If dev accuracy does not exceed label-linear by >0.5%, the anomalies may not be locally detectable or the model capacity is too low.
```
```python
"""label-conv1d: shallow 1D CNN with global max pooling for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Architecture: per-position z-scoring -> Conv1D(16 filters, kernel 5, ReLU) -> GlobalMaxPool -> Dense(2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic 0x434F4E56, d,H,C,K; float32 mean[d], std[d], conv_W[K,H], conv_b[H], fc_W[H,C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

H = 16
K = 5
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
    n, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # per-position normalization
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    X_norm = (X.astype(np.float32) - mean) / std

    # weight init (He for ReLU)
    conv_W = rng.normal(0, math.sqrt(2.0 / K), (K, H)).astype(np.float32)
    conv_b = np.zeros(H, np.float32)
    fc_W = rng.normal(0, math.sqrt(2.0 / H), (H, C)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_W, conv_b, fc_W, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    num_positions = d - K + 1
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_norm[idx]
            yy = y[idx]
            B = len(yy)

            # im2col via sliding_window_view (numpy >=1.20)
            patches = np.lib.stride_tricks.sliding_window_view(x, K, axis=1)  # (B, P, K)
            patches_flat = patches.reshape(-1, K)  # (B*P, K)

            # forward
            conv_out = patches_flat @ conv_W + conv_b  # (B*P, H)
            relu_out = np.maximum(conv_out, 0)
            relu_reshaped = relu_out.reshape(B, num_positions, H)
            pooled = relu_reshaped.max(axis=1)  # (B, H)
            logits = pooled @ fc_W + fc_b  # (B, C)

            # softmax grad
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = probs / B  # (B, C)

            # fc backward
            grad_fc_W = pooled.T @ grad_logits + L2 * fc_W
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ fc_W.T  # (B, H)

            # maxpool backward
            argmax_pos = relu_reshaped.argmax(axis=1)  # (B, H)
            grad_relu = np.zeros_like(relu_reshaped)
            for b in range(B):
                for h in range(H):
                    grad_relu[b, argmax_pos[b, h], h] = grad_pooled[b, h]
            grad_relu_flat = grad_relu.reshape(-1, H)

            # ReLU backward
            grad_conv = grad_relu_flat * (conv_out > 0)

            # conv backward
            grad_conv_W = patches_flat.T @ grad_conv + L2 * conv_W
            grad_conv_b = grad_conv.sum(axis=0)

            grads = [grad_conv_W, grad_conv_b, grad_fc_W, grad_fc_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    magic = 0x434F4E56  # 'CONV'
    out = struct.pack("<5i", magic, d, H, C, K)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_W.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_W.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: one byte class index (0/1).
 * Weights: magic 0x434F4E56, d,H,C,K; float32 mean[d], std[d], conv_W[K,H], conv_b[H], fc_W[H,C], fc_b[C]. */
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
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3], K = hd[4];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    int num_positions = d - K + 1;
    long expected = 20 + 4L * (2L * d + (long)K * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_W = std + d;
    const float *conv_b = conv_W + (long)K * H;
    const float *fc_W = conv_b + H;
    const float *fc_b = fc_W + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *x_norm = malloc(sizeof(float) * d);
    float *pooled = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            x_norm[j] = (xi[j] - mean[j]) / std[j];
        }

        for (int h = 0; h < H; h++) {
            float max_val = -1e30f;
            for (int p = 0; p < num_positions; p++) {
                float sum = conv_b[h];
                for (int kk = 0; kk < K; kk++) {
                    sum += x_norm[p + kk] * conv_W[(long)kk * H + h];
                }
                if (sum < 0) sum = 0;
                if (sum > max_val) max_val = sum;
            }
            pooled[h] = max_val;
        }

        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int h = 0; h < H; h++) {
                sum += pooled[h] * fc_W[(long)h * C + c];
            }
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```