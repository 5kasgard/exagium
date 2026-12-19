```hypothesis
Family: label-cnn1d — a tiny 1D CNN (8 filters, kernel 3, ReLU, global max-pool, linear) on per-byte normalized samples.
Why: anomalies are local (spike, step, frequency change) so a width-3 convolution can detect them better than per-byte linear features; global max-pool aggregates over time. The model has ~200 parameters, so inference is ~10× label-linear but still microseconds per item.
Failure signal: if dev accuracy ≤ label-linear (≈0.85) or CPU cost > 5× label-linear, the family is not worthwhile.
```

```python
"""label-cnn1d: 1D CNN for fixed-byte anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Architecture: per-byte z-score → Conv1D(8 filters, kernel=3, pad=1) → ReLU → GlobalMaxPool → Linear(2).
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format (little-endian):
  uint32 magic=0x434E4E31 ('CNN1')
  int32  d=64, F=8, K=3, C=2
  float32 scale[d], offset[d]   # x_norm = x*scale + offset
  float32 conv_w[F][K], conv_b[F]
  float32 fc_w[F][C], fc_b[C]
"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F, K, C = 8, 3, 2  # filters, kernel, classes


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

    # per-byte normalization
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    scale = (1.0 / sd).astype(np.float32)
    offset = (-mu / sd).astype(np.float32)
    Xn = (X.astype(np.float32) * scale + offset)  # (n, d)

    # init weights
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / (K * 1))).astype(np.float32)  # in-channels=1
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(xb):
        # xb: (b, d)
        b = xb.shape[0]
        # conv: pad=1, stride=1 -> (b, d, F)
        xb_pad = np.pad(xb, ((0, 0), (1, 1)), mode='constant')  # (b, d+2)
        conv_out = np.zeros((b, d, F), np.float32)
        for f in range(F):
            for k in range(K):
                conv_out[:, :, f] += xb_pad[:, k:k+d] * conv_w[f, k]
        conv_out += conv_b
        relu_out = np.maximum(conv_out, 0.0)
        pool_out = relu_out.max(axis=1)  # (b, F)
        logits = pool_out @ fc_w + fc_b  # (b, C)
        return conv_out, relu_out, pool_out, logits

    def backward(xb, yy, conv_out, relu_out, pool_out, logits):
        b = xb.shape[0]
        # softmax + cross-entropy gradient
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(b), yy] -= 1.0
        grad_logits = probs / b  # (b, C)

        # fc
        grad_fc_w = pool_out.T @ grad_logits + L2 * fc_w
        grad_fc_b = grad_logits.sum(axis=0)
        grad_pool = grad_logits @ fc_w.T  # (b, F)

        # max-pool
        grad_relu = np.zeros_like(relu_out)
        for i in range(b):
            for f in range(F):
                t_max = np.argmax(relu_out[i, :, f])
                grad_relu[i, t_max, f] = grad_pool[i, f]

        # ReLU
        grad_conv = grad_relu * (conv_out > 0)

        # conv
        grad_conv_w = np.zeros_like(conv_w)
        grad_conv_b = grad_conv.sum(axis=(0, 1))
        xb_pad = np.pad(xb, ((0, 0), (1, 1)), mode='constant')
        for f in range(F):
            for k in range(K):
                grad_conv_w[f, k] = (grad_conv[:, :, f] * xb_pad[:, k:k+d]).sum() + L2 * conv_w[f, k]
        # input gradient not needed
        return [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yy = Xn[idx], y[idx]
            conv_out, relu_out, pool_out, logits = forward(xb)
            grads = backward(xb, yy, conv_out, relu_out, pool_out, logits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434E4E31
    out = struct.pack("<5i", magic, d, F, K, C)
    out += scale.tobytes() + offset.tobytes()
    out += conv_w.astype("<f4").tobytes() + conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes() + fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format: see train.py. */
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
    long expected = 20L + 4L * (2L * d + (long)F * K + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *scale = (const float *)(hd + 5);
    const float *offset = scale + d;
    const float *conv_w = offset + d;
    const float *conv_b = conv_w + (long)F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64], conv_out[64][8], pool_out[8], logits[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // normalize
        for (int j = 0; j < d; j++) xn[j] = xi[j] * scale[j] + offset[j];
        // conv + ReLU
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 1;
                    float val = (idx >= 0 && idx < d) ? xn[idx] : 0.0f;
                    sum += val * conv_w[f * K + kk];
                }
                conv_out[t][f] = sum > 0.0f ? sum : 0.0f;
            }
        }
        // global max pool
        for (int f = 0; f < F; f++) {
            float m = conv_out[0][f];
            for (int t = 1; t < d; t++) if (conv_out[t][f] > m) m = conv_out[t][f];
            pool_out[f] = m;
        }
        // linear
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < F; f++) sum += pool_out[f] * fc_w[f * C + c];
            logits[c] = sum;
        }
        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```