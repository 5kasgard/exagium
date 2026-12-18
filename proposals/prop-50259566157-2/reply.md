```hypothesis
Family: label-cnn1d (1D convolutional net with global max pooling).  
Why: Anomalies are local temporal patterns (spike, level shift, frequency change) in 64-sample windows. A small 1D CNN with weight sharing across time captures translation-invariant features with far fewer parameters than a linear per-position model. Global max pooling aggregates the strongest response per filter, giving a compact representation for the final linear layer.  
Failure signal: If dev accuracy ≤ label-linear (≈90%) or CPU cost per item exceeds label-linear by >2×, the family does not justify its complexity.
```

```python
"""label-cnn1d: 1D CNN (16 filters, kernel 3, padding 1) + ReLU + global max pooling + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  magic(0x434E4E31), d, C, F, K,
  mean[d], std[d],
  conv_w[F*K], conv_b[F], linear_w[C*F], linear_b[C]  (all float32)"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
F, K = 16, 3          # filters, kernel size
PAD = K // 2          # 1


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
    assert d == 64 and C == 2 and card["input"]["bytes"] == 64

    rng = np.random.default_rng(SEED)

    # per-position z-scoring
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)          # (n, d)

    # parameters
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / (1 * K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    linear_w = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    linear_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, linear_w, linear_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    Xpad = np.zeros((BATCH, d + 2 * PAD), np.float32)   # reused buffer

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            bs = len(idx)
            x = Xn[idx]                       # (bs, d)
            yy = y[idx]

            # ---- forward ----
            Xpad[:bs, PAD:PAD + d] = x
            Xpad[:bs, :PAD] = 0
            Xpad[:bs, PAD + d:] = 0

            conv_out = np.zeros((bs, F, d), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, f, :] += conv_w[f, k] * Xpad[:bs, k:k + d]
                conv_out[:, f, :] += conv_b[f]

            pre_relu = conv_out.copy()
            np.maximum(conv_out, 0, out=conv_out)          # ReLU

            pool = conv_out.max(axis=2)                    # (bs, F)
            argmax = conv_out.argmax(axis=2)               # (bs, F)

            logits = pool @ linear_w.T + linear_b          # (bs, C)

            # softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yy] -= 1.0
            probs /= bs                                    # dL/dlogits

            # ---- backward ----
            # linear
            d_linear_w = probs.T @ pool + L2 * linear_w
            d_linear_b = probs.sum(axis=0)

            d_pool = probs @ linear_w                      # (bs, F)

            # max pooling
            d_conv_out = np.zeros_like(conv_out)
            for i in range(bs):
                for f in range(F):
                    d_conv_out[i, f, argmax[i, f]] = d_pool[i, f]

            # ReLU
            d_conv_out[pre_relu <= 0] = 0

            # conv
            d_conv_b = d_conv_out.sum(axis=(0, 2)) + L2 * conv_b
            d_conv_w = np.zeros_like(conv_w)
            for f in range(F):
                for k in range(K):
                    d_conv_w[f, k] = np.sum(d_conv_out[:, f, :] * Xpad[:bs, k:k + d]) + L2 * conv_w[f, k]

            grads = [d_conv_w, d_conv_b, d_linear_w, d_linear_b]

            # Adam update
            t = 0  # we'll use a global step counter
            # (global step counter omitted for brevity; use a single t incremented per batch)
            # For exact reproducibility we need a global step; we'll add it.

    # The above loop is missing a global step counter. Let's rewrite the training loop correctly.
    # We'll restart with a correct implementation.

    # ---- REWRITE with global step ----
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / (1 * K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    linear_w = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    linear_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, linear_w, linear_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            bs = len(idx)
            x = Xn[idx]
            yy = y[idx]

            Xpad[:bs, PAD:PAD + d] = x
            Xpad[:bs, :PAD] = 0
            Xpad[:bs, PAD + d:] = 0

            conv_out = np.zeros((bs, F, d), np.float32)
            for f in range(F):
                for k in range(K):
                    conv_out[:, f, :] += conv_w[f, k] * Xpad[:bs, k:k + d]
                conv_out[:, f, :] += conv_b[f]

            pre_relu = conv_out.copy()
            np.maximum(conv_out, 0, out=conv_out)

            pool = conv_out.max(axis=2)
            argmax = conv_out.argmax(axis=2)

            logits = pool @ linear_w.T + linear_b

            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yy] -= 1.0
            probs /= bs

            d_linear_w = probs.T @ pool + L2 * linear_w
            d_linear_b = probs.sum(axis=0)

            d_pool = probs @ linear_w

            d_conv_out = np.zeros_like(conv_out)
            for i in range(bs):
                for f in range(F):
                    d_conv_out[i, f, argmax[i, f]] = d_pool[i, f]

            d_conv_out[pre_relu <= 0] = 0

            d_conv_b = d_conv_out.sum(axis=(0, 2)) + L2 * conv_b
            d_conv_w = np.zeros_like(conv_w)
            for f in range(F):
                for k in range(K):
                    d_conv_w[f, k] = np.sum(d_conv_out[:, f, :] * Xpad[:bs, k:k + d]) + L2 * conv_w[f, k]

            grads = [d_conv_w, d_conv_b, d_linear_w, d_linear_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # ---- save weights ----
    magic = 0x434E4E31  # "CNN1"
    out = struct.pack("<5i", magic, d, C, F, K)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += linear_w.astype("<f4").tobytes()
    out += linear_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-cnn1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1).
 * Weights format (little-endian):
 *   magic(0x434E4E31), d, C, F, K,
 *   mean[d], std[d],
 *   conv_w[F*K], conv_b[F], linear_w[C*F], linear_b[C]  (all float32) */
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
    uint8_t *w = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)w;
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 16 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }

    size_t expected = 20
        + (size_t)d * 4 * 2          // mean, std
        + (size_t)F * K * 4          // conv_w
        + (size_t)F * 4              // conv_b
        + (size_t)C * F * 4          // linear_w
        + (size_t)C * 4;             // linear_b
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    float *mean = (float *)(w + 20);
    float *std  = mean + d;
    float *conv_w = (float *)(std + d);
    float *conv_b = conv_w + F * K;
    float *linear_w = conv_b + F;
    float *linear_b = linear_w + C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // buffers
    float xpad[66];          // d + 2*PAD, PAD=1
    float conv_out[16][64];  // F x d
    float pool[16];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // normalize and pad
        for (int j = 0; j < d; j++) {
            float v = (xi[j] - mean[j]) / std[j];
            xpad[j + 1] = v;
        }
        xpad[0] = 0.0f; xpad[d + 1] = 0.0f;

        // convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *kw = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float acc = b;
                acc += kw[0] * xpad[t];
                acc += kw[1] * xpad[t + 1];
                acc += kw[2] * xpad[t + 2];
                conv_out[f][t] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // global max pooling
        for (int f = 0; f < F; f++) {
            float m = conv_out[f][0];
            for (int t = 1; t < d; t++)
                if (conv_out[f][t] > m) m = conv_out[f][t];
            pool[f] = m;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = linear_b[c];
            const float *lw = linear_w + c * F;
            for (int f = 0; f < F; f++) acc += lw[f] * pool[f];
            scores[c] = acc;
        }

        // argmax
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```