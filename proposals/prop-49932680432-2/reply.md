```hypothesis
Family: label-conv1d. A tiny 1D CNN (8 filters, kernel 3, valid conv, global average pooling, linear head) on per-position z-scored bytes. It should capture local anomaly patterns (spikes, frequency shifts) that linear models miss, while staying extremely fast (≈1500 FLOPs/item). If dev accuracy does not exceed label-linear by ≥0.5% or inference cost exceeds 2× label-linear, the approach fails.
```

```python
"""label-conv1d: tiny 1D CNN for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, numpy only.
Architecture: per-position z-score -> conv1d(8 filters, kernel=3, valid) -> ReLU -> global avg pool -> linear(2).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format (little-endian):
  magic(0x434E5631), d, num_filters, kernel_size, C
  mean[d], std[d] (float32)
  conv_w[num_filters][kernel_size], conv_b[num_filters]
  lin_w[num_filters][C], lin_b[C]"""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
NUM_FILTERS = 8
KERNEL_SIZE = 3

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
    assert d == 64 and KERNEL_SIZE == 3 and NUM_FILTERS == 8

    rng = np.random.default_rng(SEED)

    # per-position normalization
    Xf = X.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    Xn = (Xf - mean) / std  # (n, 64)

    n = Xn.shape[0]
    out_len = d - KERNEL_SIZE + 1  # 62

    # init weights
    # conv: (num_filters, kernel_size)
    scale = math.sqrt(6.0 / (KERNEL_SIZE + NUM_FILTERS))
    conv_w = (rng.uniform(-1, 1, (NUM_FILTERS, KERNEL_SIZE)) * scale).astype(np.float32)
    conv_b = np.zeros(NUM_FILTERS, np.float32)
    # linear: (NUM_FILTERS, C)
    scale2 = math.sqrt(6.0 / (NUM_FILTERS + C))
    lin_w = (rng.uniform(-1, 1, (NUM_FILTERS, C)) * scale2).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(x):
        # x: (batch, 64)
        # conv valid
        z = np.zeros((x.shape[0], out_len, NUM_FILTERS), np.float32)
        for f in range(NUM_FILTERS):
            for k in range(KERNEL_SIZE):
                z[:, :, f] += x[:, k:k+out_len] * conv_w[f, k]
            z[:, :, f] += conv_b[f]
        h = np.maximum(z, 0)
        pool = h.mean(axis=1)  # (batch, NUM_FILTERS)
        logits = pool @ lin_w + lin_b  # (batch, C)
        return z, h, pool, logits

    def softmax_cross_entropy_grad(logits, y):
        # logits: (batch, C), y: (batch,)
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(y)), y] -= 1.0
        return probs / len(y)  # dL/dlogits

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = Xn[idx]
            yb = y[idx]

            z, h, pool, logits = forward(xb)
            dlogits = softmax_cross_entropy_grad(logits, yb).astype(np.float32)

            # linear grads
            dlin_w = pool.T @ dlogits + L2 * lin_w
            dlin_b = dlogits.sum(axis=0)
            dpool = dlogits @ lin_w.T  # (batch, NUM_FILTERS)

            # pool grad (avg over positions)
            dh = np.repeat(dpool[:, np.newaxis, :], out_len, axis=1) / out_len  # (batch, out_len, NUM_FILTERS)

            # ReLU grad
            dz = dh * (z > 0)

            # conv grads
            dconv_w = np.zeros_like(conv_w)
            dconv_b = np.zeros_like(conv_b)
            for f in range(NUM_FILTERS):
                dconv_b[f] = dz[:, :, f].sum()
                for k in range(KERNEL_SIZE):
                    dconv_w[f, k] = (dz[:, :, f] * xb[:, k:k+out_len]).sum()
            dconv_w += L2 * conv_w

            grads = [dconv_w, dconv_b, dlin_w, dlin_b]
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # magic, d, num_filters, kernel_size, C
    header = struct.pack("<5i", 0x434E5631, d, NUM_FILTERS, KERNEL_SIZE, C)
    body = (
        mean.astype("<f4").tobytes() +
        std.astype("<f4").tobytes() +
        conv_w.astype("<f4").tobytes() +
        conv_b.astype("<f4").tobytes() +
        lin_w.astype("<f4").tobytes() +
        lin_b.astype("<f4").tobytes()
    )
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
    uint8_t *wbytes = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wbytes;
    if (nw < 20 || hd[0] != 0x434E5631) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int out_len = d - K + 1;  // 62
    size_t expected = 20 + (size_t)(d + d + F*K + F + F*C + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld vs %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (size_t)F * K;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float xn[64];
    float z[62][8];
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
            for (int p = 0; p < out_len; p++) {
                float acc = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    acc += xn[p + kk] * conv_w[f * K + kk];
                }
                z[p][f] = acc > 0.0f ? acc : 0.0f;
            }
        }

        // global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int p = 0; p < out_len; p++) sum += z[p][f];
            pool[f] = sum / out_len;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = lin_b[c];
            for (int f = 0; f < F; f++) {
                acc += pool[f] * lin_w[f * C + c];
            }
            logits[c] = acc;
        }

        // argmax
        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```