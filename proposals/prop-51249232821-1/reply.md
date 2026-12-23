```hypothesis
We propose label-cnn1d: a tiny 1D CNN (8 filters, kernel 3, ReLU, global average pooling, dense to 2 classes).
It captures local temporal patterns (spikes, level shifts, frequency changes) that a linear model misses,
while staying minuscule (~100 params, <1k FLOPs/item). If dev accuracy does not beat label-linear by ≥0.5%,
the architecture is insufficient for this anomaly structure.
```

```python
"""label-cnn1d: tiny 1D CNN for 64-byte ordinal windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-position z-score -> Conv1D(8 filters, kernel=3, pad=same) -> ReLU
-> GlobalAvgPool -> Dense(2) -> softmax. Trained with Adam (lr=3e-3, L2=1e-4).
Weights file: magic 0x434E4E31, d, F, K, C; float32 mean[d], std[d],
conv_w[F][K], conv_b[F], dense_w[F][C], dense_b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
F, K, C = 8, 3, 2          # filters, kernel size, classes
PAD = K // 2               # same padding


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = (X.astype(np.float32) - mu) / sd           # (n, d)

    # parameters
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    dense_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    dense_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, dense_w, dense_b]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(z):                 # z: (batch, d)
        # conv1d same padding
        b = z.shape[0]
        # pad with zeros
        zp = np.pad(z, ((0, 0), (PAD, PAD)), mode='constant')   # (b, d+2)
        # sliding windows: (b, d, K)
        windows = np.lib.stride_tricks.sliding_window_view(zp, K, axis=1)
        # conv: (b, d, F)
        conv_out = np.einsum('bdk,fk->bdf', windows, conv_w) + conv_b
        relu = np.maximum(conv_out, 0)
        # global average pool over time
        pooled = relu.mean(axis=1)                 # (b, F)
        logits = pooled @ dense_w + dense_b        # (b, C)
        return logits, pooled, relu

    def loss_grad(logits, yy):
        # softmax cross-entropy gradient wrt logits
        max_log = logits.max(axis=1, keepdims=True)
        exp = np.exp(logits - max_log)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return probs.astype(np.float32) / len(yy)   # (b, C)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits, pooled, relu = forward(z)
            g_logits = loss_grad(logits, yy)                 # (b, C)

            # dense gradients
            g_dense_w = pooled.T @ g_logits + L2 * dense_w   # (F, C)
            g_dense_b = g_logits.sum(axis=0)                 # (C)

            # backprop through pool (average over time)
            g_pooled = g_logits @ dense_w.T                  # (b, F)
            g_relu = g_pooled[:, :, None] / d                # (b, F, 1) -> broadcast to (b, d, F)
            # ReLU mask
            g_relu = g_relu * (relu > 0)                     # (b, d, F)

            # conv gradients
            # g_relu: (b, d, F), windows: (b, d, K)
            g_conv_w = np.einsum('bdk,bdf->fk', windows, g_relu) + L2 * conv_w
            g_conv_b = g_relu.sum(axis=(0, 1))

            grads = [g_conv_w, g_conv_b, g_dense_w, g_dense_b]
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
    hdr = struct.pack("<5i", magic, d, F, K, C)
    body = (mu.tobytes() + sd.tobytes() +
            conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes() +
            dense_w.astype("<f4").tobytes() + dense_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(hdr + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte class (0/1).
 * Weights format: magic 0x434E4E31, int32 d,F,K,C; float32 mean[d], std[d],
 * conv_w[F][K], conv_b[F], dense_w[F][C], dense_b[C]. */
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
    int PAD = K / 2;
    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *dense_w = conv_b + F;
    const float *dense_b = dense_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(d * sizeof(float));
    float *conv_out = malloc((long)d * F * sizeof(float));
    float *pooled = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize
        for (int j = 0; j < d; j++)
            norm[j] = (xi[j] - mean[j]) / std[j];

        // conv1d same padding (zero pad)
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - PAD;
                    if (idx >= 0 && idx < d)
                        sum += norm[idx] * conv_w[(long)f * K + kk];
                }
                conv_out[(long)t * F + f] = sum > 0 ? sum : 0;  // ReLU
            }
        }

        // global average pool
        for (int f = 0; f < F; f++) {
            float s = 0;
            for (int t = 0; t < d; t++) s += conv_out[(long)t * F + f];
            pooled[f] = s / d;
        }

        // dense
        for (int c = 0; c < C; c++) {
            float s = dense_b[c];
            for (int f = 0; f < F; f++) s += pooled[f] * dense_w[(long)f * C + c];
            logits[c] = s;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;

        put_rec(stdout, &best, 1);
    }
    return 0;
}
```