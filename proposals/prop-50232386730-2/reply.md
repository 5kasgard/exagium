```hypothesis
Family: label-cnn1d. A tiny 1D CNN (kernel=3, 8 filters, ReLU, global average pooling, linear) exploits local temporal patterns in the 64-sample sinusoids. Anomalies (spikes, level shifts, frequency changes) produce distinct local signatures that a linear per-position model misses. The model has ~50 parameters, so inference is a few hundred FLOPs per item. If dev accuracy does not exceed label-linear by >1%, the family is not justified.
```

```python
"""label-cnn1d: tiny 1D CNN for fixed-size byte sequences.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format: magic 0x434E4E31, d, C, K, F; then float32 arrays:
conv_w[F,K], conv_b[F], fc_w[F,C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

KERNEL = 3
FILTERS = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    # Normalize bytes to [-1, 1]
    Xf = (X.astype(np.float32) - 127.5) / 127.5

    rng = np.random.default_rng(SEED)
    # He init for conv (fan_in = KERNEL)
    conv_w = (rng.normal(0, math.sqrt(2.0 / KERNEL), (FILTERS, KERNEL)).astype(np.float32))
    conv_b = np.zeros(FILTERS, np.float32)
    # He init for fc (fan_in = FILTERS)
    fc_w = (rng.normal(0, math.sqrt(2.0 / FILTERS), (FILTERS, C)).astype(np.float32))
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xf[idx]          # (B, d)
            yy = y[idx]          # (B,)
            B = x.shape[0]

            # Pad: (B, d+2)
            x_pad = np.pad(x, ((0, 0), (1, 1)), mode='constant')
            # Windowed view: (B, d, KERNEL)
            win = np.lib.stride_tricks.sliding_window_view(x_pad, KERNEL, axis=1)
            # Conv: (B, d, FILTERS)
            conv = np.einsum('bik,kf->bif', win, conv_w) + conv_b
            relu = np.maximum(conv, 0)
            # Global average pool: (B, FILTERS)
            pool = relu.mean(axis=1)
            # Logits: (B, C)
            logits = pool @ fc_w + fc_b

            # Softmax cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            d_logits = probs / B  # (B, C)

            # FC gradients
            d_fc_w = pool.T @ d_logits + L2 * fc_w
            d_fc_b = d_logits.sum(axis=0)
            d_pool = d_logits @ fc_w.T  # (B, FILTERS)

            # ReLU + pool gradients
            d_relu = (d_pool[:, None, :] / d) * (conv > 0)  # (B, d, FILTERS)

            # Conv gradients
            d_conv_w = np.einsum('bik,bif->kf', win, d_relu) + L2 * conv_w
            d_conv_b = d_relu.sum(axis=(0, 1))

            grads = [d_conv_w, d_conv_b, d_fc_w, d_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x434E4E31  # "CNN1"
    header = struct.pack("<iiiii", magic, d, C, KERNEL, FILTERS)
    body = (conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: 1-byte class index per record. */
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
    int d = hd[1], C = hd[2], K = hd[3], F = hd[4];
    if (C < 1 || C > 256 || K != 3 || F != 8 || d != 64) { fprintf(stderr, "bad weights config\n"); return 3; }
    long expected = 20 + 4L * (F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *conv_w = (const float *)(hd + 5);
    const float *conv_b = conv_w + F * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float pool[F];
    float scores[C];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input to [-1,1]
        float in[64];
        for (int j = 0; j < d; j++) in[j] = (xi[j] - 127.5f) / 127.5f;

        // Conv + ReLU + accumulate for global average pooling
        for (int f = 0; f < F; f++) pool[f] = 0.0f;
        for (int p = 0; p < d; p++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = p + kk - 1;  // kernel centered at p, padding 1
                    if (idx >= 0 && idx < d) sum += in[idx] * conv_w[f * K + kk];
                }
                if (sum > 0.0f) pool[f] += sum;
            }
        }
        // Average pooling
        for (int f = 0; f < F; f++) pool[f] /= d;

        // FC
        for (int c = 0; c < C; c++) scores[c] = fc_b[c];
        for (int f = 0; f < F; f++) {
            float pf = pool[f];
            for (int c = 0; c < C; c++) scores[c] += pf * fc_w[f * C + c];
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```