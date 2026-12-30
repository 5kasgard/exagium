```hypothesis
Family: tiny-conv1d – a 1-layer 1D CNN (16 filters, kernel 3, ReLU, global average pooling, linear) with global input normalization.
Why: The anomaly windows are 64-sample quantized sinusoids; anomalies are local (spike, level shift, frequency change). A small translation-invariant convolution can detect these local patterns better than a per-position linear model, while staying extremely lightweight (≈100 parameters, ~5k instructions/item).
Failure signal: If dev accuracy ≤ label-linear (≈0.9695) or instructions/item exceed 10k, the family does not justify its complexity.
```

```python
"""Tiny 1D convolutional family for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input (64) -> global normalization -> Conv1d(1->16, k=3, pad=1) -> ReLU -> GlobalAvgPool -> Linear(16->2).
Deterministic (seed 1), Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights layout (little-endian):
  uint32 magic=0x434E5631, version=1, d=64, F=16, K=3, C=2
  float32 mean, std
  float32 conv_w[F*K], conv_b[F], lin_w[F*C], lin_b[C]"""
import json, math, struct, sys

import numpy as np

F, K = 16, 3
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
    C = card["classes"]
    assert d == 64 and C == 2

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Global normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean()
    std = Xf.std() or 1.0
    Xn = (Xf - mean) / std  # (n, 64)

    rng = np.random.default_rng(SEED)
    # Xavier init
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Precompute patches indices for convolution with padding=1
    # We'll use as_strided for efficient patch extraction
    from numpy.lib.stride_tricks import as_strided

    def get_patches(x):  # x: (B, 64) -> (B, 64, 3)
        x_pad = np.pad(x, ((0, 0), (1, 1)), mode='constant')  # (B, 66)
        return as_strided(x_pad, shape=(x.shape[0], 64, 3),
                          strides=(x_pad.strides[0], x_pad.strides[1], x_pad.strides[1]))

    def forward_backward(xb, yb):
        B = xb.shape[0]
        patches = get_patches(xb)  # (B, 64, 3)
        # Conv: (B, 64, 3) @ (3, F) -> (B, 64, F)
        conv_out = np.matmul(patches, conv_w.T) + conv_b  # (B, 64, F)
        relu_out = np.maximum(conv_out, 0)
        pool_out = relu_out.mean(axis=1)  # (B, F)
        logits = pool_out @ lin_w + lin_b  # (B, C)

        # Softmax cross-entropy
        logits_max = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - logits_max)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()

        # Backward
        dlogits = probs.copy()
        dlogits[np.arange(B), yb] -= 1.0
        dlogits /= B

        dlin_w = pool_out.T @ dlogits + L2 * lin_w
        dlin_b = dlogits.sum(axis=0)

        dpool = dlogits @ lin_w.T  # (B, F)
        # Avg pool gradient: each of 64 positions gets 1/64 of dpool
        drelu = dpool[:, None, :] / 64.0  # (B, 1, F)
        # ReLU mask
        drelu *= (conv_out > 0).astype(np.float32)  # (B, 64, F)

        # Conv gradients
        # dconv_w: (F, K) = sum_{b,t} drelu[b,t,f] * patches[b,t,k]
        dconv_w = np.matmul(drelu.transpose(2, 0, 1).reshape(F, -1),
                            patches.reshape(-1, K)) / B + L2 * conv_w
        dconv_b = drelu.sum(axis=(0, 1)) / B

        return loss, [dconv_w, dconv_b, dlin_w, dlin_b]

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = Xn[idx], y[idx]
            loss, grads = forward_backward(xb, yb)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x434E5631  # 'CNV1'
    header = struct.pack("<6I", magic, 1, d, F, K, C)
    body = (np.array([mean, std], dtype=np.float32).tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Tiny 1D convolutional inference: ./infer weights.bin in.rec N
 * Weights layout (little-endian):
 *   uint32 magic=0x434E5631, version=1, d=64, F=16, K=3, C=2
 *   float32 mean, std
 *   float32 conv_w[F*K], conv_b[F], lin_w[F*C], lin_b[C] */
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
    if (nw < 24) { fprintf(stderr, "weights too small\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x434E5631 || hd[1] != 1) { fprintf(stderr, "bad magic/version\n"); return 3; }
    int d = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || F != 16 || K != 3 || C != 2) { fprintf(stderr, "unexpected architecture\n"); return 3; }
    size_t expected = 24 + 2*4 + (size_t)F*K*4 + F*4 + (size_t)F*C*4 + C*4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *fp = (const float *)(wb + 24);
    float mean = fp[0], std = fp[1];
    const float *conv_w = fp + 2;
    const float *conv_b = conv_w + F * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float in_f[64];
    float conv_out[64 * 16];  // max 64*16
    float pool_out[16];
    float logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) in_f[j] = (xi[j] - mean) / std;

        // Convolution with padding=1
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1;  // because padding=1
                    if (idx >= 0 && idx < d) sum += in_f[idx] * w[kk];
                }
                conv_out[t * F + f] = sum > 0.0f ? sum : 0.0f;  // ReLU
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < d; t++) sum += conv_out[t * F + f];
            pool_out[f] = sum / d;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * lin_w[f * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = (logits[1] > logits[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```