```hypothesis
Family: label-conv1d (1D convolution + global max pooling + linear). Anomalies are local (spike) or global (level shift, frequency change) temporal patterns; a small 1D convnet with weight sharing across the 64-sample sequence can detect these with far fewer parameters than label-linear's per-position lookup tables. We use 8 filters of kernel 5, ReLU, global max pooling, and a 2-class linear head. Expect higher dev accuracy than label-linear at similar or lower CPU cost. Failure: dev accuracy ≤ label-linear or inference cost > 2× label-linear.
```

```python
"""label-conv1d: 1D conv (K filters, kernel L) + global max pool + linear head for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Exports: magic 0x434F4E56, d, K, L, C; float32 mean[d], inv_std[d], conv_w[K][L], conv_b[K], fc_w[K][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

K, L = 8, 5          # 8 filters, kernel size 5
SEED, LR, L2, BATCH, EPOCHS = 1, 1e-3, 1e-5, 64, 30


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

    # per-position normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std < 1e-8] = 1.0
    inv_std = 1.0 / std
    Xn = (Xf - mean) * inv_std                     # (n, d)

    rng = np.random.default_rng(SEED)
    # He init for conv (ReLU)
    conv_w = (rng.normal(0, math.sqrt(2.0 / L), (K, L))).astype(np.float32)
    conv_b = np.zeros(K, np.float32)
    # linear head init
    fc_w = (rng.normal(0, math.sqrt(2.0 / K), (K, C))).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    T = d - L + 1  # conv output length

    def forward(z):       # z: (batch, d)
        # conv + ReLU
        out = np.zeros((z.shape[0], T, K), np.float32)
        for k in range(K):
            w = conv_w[k]
            for i in range(T):
                out[:, i, k] = np.dot(z[:, i:i+L], w) + conv_b[k]
        np.maximum(out, 0, out=out)
        # global max pool
        pooled = out.max(axis=1)                 # (batch, K)
        # linear
        logits = pooled @ fc_w + fc_b            # (batch, C)
        return out, pooled, logits

    def loss_grad(logits, yy):
        # softmax cross-entropy gradient
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z, yy = Xn[idx], y[idx]
            conv_out, pooled, logits = forward(z)
            g_logits = loss_grad(logits, yy)                 # (batch, C)
            # fc gradients
            g_fc_w = pooled.T @ g_logits + L2 * fc_w
            g_fc_b = g_logits.sum(axis=0)
            # backprop to pooled
            g_pooled = g_logits @ fc_w.T                     # (batch, K)
            # backprop through max pool (straight-through where max occurred)
            g_conv = np.zeros_like(conv_out)
            for b in range(z.shape[0]):
                for k in range(K):
                    max_pos = np.argmax(conv_out[b, :, k])
                    if conv_out[b, max_pos, k] > 0:
                        g_conv[b, max_pos, k] = g_pooled[b, k]
            # conv gradients
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            for k in range(K):
                g_conv_b[k] = g_conv[:, :, k].sum()
                for i in range(T):
                    g_conv_w[k] += (z[:, i:i+L].T @ g_conv[:, i, k])
            g_conv_w += L2 * conv_w
            grads = [g_conv_w, g_conv_b, g_fc_w, g_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434F4E56  # "CONV"
    header = struct.pack("<5i", magic, d, K, L, C)
    body = (mean.astype("<f4").tobytes() +
            inv_std.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0/1). */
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
    int d = hd[1], K = hd[2], L = hd[3], C = hd[4];
    if (d != 64 || C != 2 || K <= 0 || L <= 0 || L > d) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int T = d - L + 1;
    long expected = 20L + 4L * (2L * d + (long)K * L + K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *inv_std = mean + d;
    const float *conv_w = inv_std + d;
    const float *conv_b = conv_w + (long)K * L;
    const float *fc_w = conv_b + K;
    const float *fc_b = fc_w + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *norm = malloc(sizeof(float) * d);
    float *max_pool = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++)
            norm[j] = (xi[j] - mean[j]) * inv_std[j];

        for (int f = 0; f < K; f++) max_pool[f] = -INFINITY;
        for (int f = 0; f < K; f++) {
            const float *w = conv_w + (long)f * L;
            float b = conv_b[f];
            for (int t = 0; t < T; t++) {
                float sum = b;
                for (int l = 0; l < L; l++) sum += norm[t + l] * w[l];
                if (sum < 0) sum = 0;
                if (sum > max_pool[f]) max_pool[f] = sum;
            }
        }

        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int f = 0; f < K; f++) sum += max_pool[f] * fc_w[(long)f * C + c];
            logits[c] = sum;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```