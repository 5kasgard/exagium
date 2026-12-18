```hypothesis
Family: label-cnn1d — a tiny 1D convolutional network (8 filters, kernel 3, global max-pool, 2-class dense).
Why: Anomalies (spikes, level shifts, frequency changes) are local temporal patterns; a small CNN can detect them with translation invariance, while per-byte linear models cannot. The model has only ~50 parameters, so inference is fast and memory tiny.
Failure signal: If dev accuracy does not exceed label-linear (≈90%+), the CNN capacity or training regimen is insufficient for this signal-to-noise ratio.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1D(8 filters, kernel=3, stride=1, valid) -> ReLU
              -> GlobalMaxPool -> Dense(2) -> argmax.
Weights format (little-endian):
  int32 magic=0x434E4E31, d=64, F=8, K=3, C=2
  float32 mean[d], std[d]
  float32 conv_w[F][K], conv_b[F]
  float32 dense_w[F][C], dense_b[C]
"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
F, K, C = 8, 3, 2  # filters, kernel size, classes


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # per-position normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (n, d)

    # He initialization for ReLU
    conv_w = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    dense_w = rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32)
    dense_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, dense_w, dense_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (b, d)
            yy = y[idx]          # (b,)

            # forward
            # conv: (b, d-K+1, F)
            b = x.shape[0]
            conv_out = np.zeros((b, d - K + 1, F), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, :, f] += x[:, k:k + d - K + 1] * conv_w[f, k]
            conv_out += conv_b
            relu = np.maximum(conv_out, 0)
            pool = relu.max(axis=1)          # (b, F)
            logits = pool @ dense_w + dense_b  # (b, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            probs /= b

            # backward
            # dense
            grad_dense_w = pool.T @ probs + L2 * dense_w
            grad_dense_b = probs.sum(axis=0)
            # pool -> relu (max gradient routing)
            grad_pool = probs @ dense_w.T       # (b, F)
            grad_relu = np.zeros_like(relu)
            # argmax positions per filter per sample
            max_pos = relu.argmax(axis=1)       # (b, F)
            for i in range(b):
                for f in range(F):
                    grad_relu[i, max_pos[i, f], f] = grad_pool[i, f]
            # conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                grad_conv_b[f] = grad_relu[:, :, f].sum()
                for k in range(K):
                    grad_conv_w[f, k] = (x[:, k:k + d - K + 1] * grad_relu[:, :, f]).sum()
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_dense_w, grad_dense_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434E4E31  # 'CNN1'
    out = struct.pack("<5i", magic, d, F, K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += dense_w.astype("<f4").tobytes()
    out += dense_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Each input record = 64 bytes. Output = 1 byte class (0 or 1).
 * Weights format (little-endian):
 *   int32 magic=0x434E4E31, d=64, F=8, K=3, C=2
 *   float32 mean[d], std[d]
 *   float32 conv_w[F][K], conv_b[F]
 *   float32 dense_w[F][C], dense_b[C]
 */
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
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20L + 4L * (2*d + F*K + F + F*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + F * K;
    const float *dense_w = conv_b + F;
    const float *dense_b = dense_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float xn[64];
    float conv_out[62][8];
    float pool[8];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // conv + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t <= d - K; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    sum += xn[t + kk] * w[kk];
                }
                conv_out[t][f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float m = conv_out[0][f];
            for (int t = 1; t <= d - K; t++) {
                if (conv_out[t][f] > m) m = conv_out[t][f];
            }
            pool[f] = m;
        }

        // dense
        for (int c = 0; c < C; c++) {
            float sum = dense_b[c];
            for (int f = 0; f < F; f++) {
                sum += pool[f] * dense_w[f * C + c];
            }
            logits[c] = sum;
        }

        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```