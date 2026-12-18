```hypothesis
The label-conv1d family adds a tiny 1D convolution (8 filters, kernel 3) + ReLU + global average pooling before the linear head. This captures local temporal patterns (spikes, level shifts, frequency changes) that per-position linear models miss. With ~200 float32 parameters and ~2k FLOPs/item, it should beat label-linear on dev accuracy at similar CPU cost. If dev accuracy does not improve by ≥0.5% absolute, the hypothesis is falsified.
```

```python
"""label-conv1d: 1D conv (F filters, kernel K) + ReLU + global avg pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format (little-endian):
  uint32 magic=0x434F4E56 ('CONV'), int32 d, F, K, C;
  float32 mean[d], std[d];
  float32 conv_w[F][K], conv_b[F];
  float32 lin_w[F][C], lin_b[C]."""
import json, math, struct, sys

import numpy as np

F, K = 8, 3          # 8 filters, kernel 3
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
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # per-position z-scoring
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = (X.astype(np.float32) - mu) / sd          # (n, d)

    # parameters
    conv_w = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w  = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    lin_b  = np.zeros(C, np.float32)
    params = [conv_w, conv_b, lin_w, lin_b]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Z.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    out_len = d - K + 1

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]                 # (b, d), (b,)
            b = z.shape[0]

            # forward
            # conv: (b, out_len, F)
            conv_out = np.zeros((b, out_len, F), np.float32)
            for f in range(F):
                for l in range(K):
                    conv_out[:, :, f] += z[:, l:l+out_len] * conv_w[f, l]
            conv_out += conv_b
            relu = np.maximum(conv_out, 0)
            pool = relu.mean(axis=1)               # (b, F)
            logits = pool @ lin_w + lin_b          # (b, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b                # (b, C)

            # backprop
            grad_lin_w = pool.T @ grad_logits + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pool = grad_logits @ lin_w.T       # (b, F)
            grad_relu = grad_pool[:, None, :] * (conv_out > 0)  # (b, out_len, F)
            grad_conv_b = grad_relu.sum(axis=(0, 1))
            grad_conv_w = np.zeros_like(conv_w)
            for f in range(F):
                for l in range(K):
                    grad_conv_w[f, l] = (z[:, l:l+out_len] * grad_relu[:, :, f]).sum(axis=0)
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x434F4E56
    out = struct.pack("<5i", magic, d, F, K, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=64). Output: 1 byte class index. */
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
    uint32_t k = buf[*pos] | buf[*pos+1]<<8 | buf[*pos+2]<<16 | (uint32_t)buf[*pos+3]<<24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k&255, k>>8&255, k>>16&255, k>>24};
    fwrite(h,1,4,f); fwrite(r,1,k,f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (C < 1 || C > 256 || F < 1 || K < 1 || d < K) { fprintf(stderr, "bad dims\n"); return 3; }
    int out_len = d - K + 1;
    size_t expected = 20
        + (size_t)d * 2 * 4          /* mean, std */
        + (size_t)F * K * 4          /* conv_w */
        + (size_t)F * 4              /* conv_b */
        + (size_t)F * C * 4          /* lin_w */
        + (size_t)C * 4;             /* lin_b */
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 5);
    const float *std  = mean + d;
    const float *conv_w = std + d;
    const float *conv_b = conv_w + (size_t)F * K;
    const float *lin_w  = conv_b + F;
    const float *lin_b  = lin_w  + (size_t)F * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(d * sizeof(float));
    float *conv_out = malloc(out_len * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        /* normalize */
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) / std[j];

        /* conv + ReLU */
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < out_len; t++) {
                float acc = b;
                for (int l = 0; l < K; l++) acc += z[t + l] * w[l];
                conv_out[t * F + f] = acc > 0 ? acc : 0;
            }
        }

        /* global average pool */
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < out_len; t++) sum += conv_out[t * F + f];
            pool[f] = sum / out_len;
        }

        /* linear */
        for (int c = 0; c < C; c++) {
            float acc = lin_b[c];
            for (int f = 0; f < F; f++) acc += pool[f] * lin_w[f * C + c];
            logits[c] = acc;
        }

        /* argmax */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```