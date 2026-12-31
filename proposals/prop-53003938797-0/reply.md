```hypothesis
Family: label-cnn1d (1D convolutional network with global average pooling).
Why: Anomalies are local temporal patterns (spikes, level shifts, frequency changes) that 1D convolutions can capture better than a linear model on raw bytes. The fixed window length (64) and single channel make a tiny CNN (16 filters, kernel 5) very cheap.
Failure signal: If dev accuracy does not exceed label-linear, the patterns may be too subtle for this capacity or the linear model already exploits per-position statistics optimally.
```

```python
"""label-cnn1d: 1D CNN for fixed-length byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: per-position z-score -> Conv1D(1->F, kernel=K, padding=same) -> ReLU -> GlobalAvgPool -> Linear(F->C).
Exported as float32: magic 0x434E4E31, d, F, K, C; means[d], stds[d], W_conv[F*K], b_conv[F], W_lin[C*F], b_lin[C].
Deterministic (seed 1), single thread, Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))."""
import json, math, struct, sys

import numpy as np

F = 16          # number of filters
K = 5           # kernel size (odd)
PAD = K // 2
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
    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std   # (n, d)

    # parameters
    # conv: (F, 1, K) -> we store as (F, K)
    W_conv = (rng.normal(0, math.sqrt(2.0 / K), (F, K))).astype(np.float32)
    b_conv = np.zeros(F, np.float32)
    # linear: (C, F)
    W_lin = (rng.normal(0, math.sqrt(2.0 / F), (C, F))).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (B, d)
            yy = y[idx]          # (B,)
            B = x.shape[0]

            # forward
            # conv: (B, d, F)
            conv_out = np.zeros((B, d, F), np.float32)
            for f in range(F):
                w = W_conv[f]    # (K,)
                for k in range(K):
                    # input slice with zero padding
                    left = max(0, -k + PAD)
                    right = min(d, d - k + PAD)
                    src_start = left + k - PAD
                    dst_start = left
                    length = right - left
                    if length > 0:
                        conv_out[:, dst_start:dst_start+length, f] += x[:, src_start:src_start+length, None] * w[k]
            conv_out += b_conv
            relu_out = np.maximum(conv_out, 0)
            pool_out = relu_out.mean(axis=1)                 # (B, F)
            logits = pool_out @ W_lin.T + b_lin              # (B, C)

            # softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            probs /= B                                        # dL/dlogits

            # backward
            # linear
            dW_lin = probs.T @ pool_out + L2 * W_lin
            db_lin = probs.sum(axis=0)
            dpool = probs @ W_lin                             # (B, F)

            # global avg pool
            drelu = dpool[:, None, :] / d                     # (B, 1, F) broadcast to (B, d, F)

            # ReLU
            dconv = drelu * (conv_out > 0)

            # conv
            dW_conv = np.zeros_like(W_conv)
            db_conv = dconv.sum(axis=(0, 1))
            for f in range(F):
                for k in range(K):
                    left = max(0, -k + PAD)
                    right = min(d, d - k + PAD)
                    src_start = left + k - PAD
                    dst_start = left
                    length = right - left
                    if length > 0:
                        dW_conv[f, k] = (dconv[:, dst_start:dst_start+length, f] * x[:, src_start:src_start+length]).sum()
            dW_conv += L2 * W_conv

            grads = [dW_conv, db_conv, dW_lin, db_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # export
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<5i", magic, d, F, K, C)
    body = (mean.astype("<f4").tobytes() +
            std.astype("<f4").tobytes() +
            W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_lin.astype("<f4").tobytes() +
            b_lin.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output record: 1 byte (class 0/1).
 * Weights format: magic 0x434E4E31, int32 d, F, K, C; float32 mean[d], std[d], W_conv[F*K], b_conv[F], W_lin[C*F], b_lin[C].
 * Conv1D with padding=K/2, ReLU, global average pooling, linear. */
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
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    int PAD = K / 2;
    long expected = 20L + 4L * (d + d + (long)F * K + F + (long)C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *W_conv = std + d;
    const float *b_conv = W_conv + (long)F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *in_norm = (float *)malloc(d * sizeof(float));
    float *conv_out = (float *)malloc(d * F * sizeof(float));
    float *pool_out = (float *)malloc(F * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            float m = mean[j], s = std[j];
            in_norm[j] = (xi[j] - m) / s;
        }

        // conv1d + bias
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float acc = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - PAD;
                    if (idx >= 0 && idx < d) {
                        acc += in_norm[idx] * W_conv[f * K + kk];
                    }
                }
                conv_out[t * F + f] = acc;
            }
        }

        // ReLU and global average pool (sum then divide)
        for (int f = 0; f < F; f++) pool_out[f] = 0.0f;
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float v = conv_out[t * F + f];
                if (v > 0) pool_out[f] += v;
            }
        }
        for (int f = 0; f < F; f++) pool_out[f] /= d;

        // linear
        for (int c = 0; c < C; c++) {
            float acc = b_lin[c];
            for (int f = 0; f < F; f++) {
                acc += pool_out[f] * W_lin[c * F + f];
            }
            logits[c] = acc;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(in_norm); free(conv_out); free(pool_out); free(logits);
    if (x) free(x);
    return 0;
}
```