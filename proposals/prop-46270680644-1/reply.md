```hypothesis
Family: label-conv1d – a tiny 1D convolutional network (conv1d → ReLU → global average pool → linear).  
Why: Optdigits pixels are in row-major order; adjacent pixels in a row are neighbors in the 1D sequence. A width-3 1D convolution captures these local correlations with weight sharing, which a per-pixel linear model (label-linear) cannot. The model is extremely small (~300 params) so inference stays fast.  
Failure signal: If dev accuracy ≤ 0.961 (label-linear) or instr/item > 2× label-linear, the inductive bias doesn't pay off.
```

```python
"""label-conv1d: 1D convolutional family for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: input bytes → normalize /16 → conv1d(C_out=16, K=3, pad=1) → ReLU → global avg pool → linear(10) → softmax.
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Deterministic seed=1.
Weights format (little-endian): magic(0x564E4F43), d, C_out, K, C; then float32 arrays:
  conv_w[C_out][K], conv_b[C_out], fc_w[C_out][C], fc_b[C]."""
import json, math, struct, sys

import numpy as np

C_OUT, K, SEED = 16, 3, 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]  # 64
    assert d == 64, "conv1d expects 64 bytes (8x8)"

    # Normalize to [0,1]
    X = (X_bytes.astype(np.float32) / 16.0).reshape(-1, 1, d)  # (N, 1, 64)

    rng = np.random.default_rng(SEED)
    # He init for conv
    conv_w = (rng.normal(0, math.sqrt(2.0 / K), (C_OUT, 1, K)).astype(np.float32))
    conv_b = np.zeros(C_OUT, np.float32)
    # Xavier for fc
    fc_w = (rng.normal(0, math.sqrt(2.0 / C_OUT), (C_OUT, C)).astype(np.float32))
    fc_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def conv1d(x):  # x: (B, 1, 64) -> (B, C_OUT, 64)
        B = x.shape[0]
        out = np.zeros((B, C_OUT, d), np.float32)
        for c in range(C_OUT):
            w = conv_w[c, 0]  # (K,)
            b = conv_b[c]
            # padding=1
            out[:, c, 0] = x[:, 0, 0] * w[1] + x[:, 0, 1] * w[2] + b
            for i in range(1, d - 1):
                out[:, c, i] = (x[:, 0, i - 1] * w[0] + x[:, 0, i] * w[1] + x[:, 0, i + 1] * w[2] + b)
            out[:, c, d - 1] = x[:, 0, d - 2] * w[0] + x[:, 0, d - 1] * w[1] + b
        return np.maximum(out, 0)  # ReLU

    def forward(x):
        h = conv1d(x)                 # (B, C_OUT, 64)
        pool = h.mean(axis=2)         # (B, C_OUT)
        logits = pool @ fc_w + fc_b   # (B, C)
        return logits, pool, h

    def softmax_grad(logits, yy):
        P = np.exp(logits - logits.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, pool, h = forward(xb)
            g_logits = softmax_grad(logits, yb)  # (B, C)

            # fc gradients
            g_fc_w = pool.T @ g_logits + L2 * fc_w
            g_fc_b = g_logits.sum(0)
            g_pool = g_logits @ fc_w.T  # (B, C_OUT)

            # conv gradients (through ReLU and pool)
            g_h = (g_pool[:, :, None] / d) * (h > 0)  # (B, C_OUT, 64)
            # conv_w grad: for each filter c, sum over batch and positions
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            for c in range(C_OUT):
                # positions 0..63 with padding
                # i=0: uses x[:,1] (w[1]) and x[:,2] (w[2])
                g_conv_w[c, 0, 1] += np.sum(g_h[:, c, 0] * xb[:, 0, 0])
                g_conv_w[c, 0, 2] += np.sum(g_h[:, c, 0] * xb[:, 0, 1])
                # i=1..62
                for i in range(1, d - 1):
                    g_conv_w[c, 0, 0] += np.sum(g_h[:, c, i] * xb[:, 0, i - 1])
                    g_conv_w[c, 0, 1] += np.sum(g_h[:, c, i] * xb[:, 0, i])
                    g_conv_w[c, 0, 2] += np.sum(g_h[:, c, i] * xb[:, 0, i + 1])
                # i=63
                g_conv_w[c, 0, 0] += np.sum(g_h[:, c, d - 1] * xb[:, 0, d - 2])
                g_conv_w[c, 0, 1] += np.sum(g_h[:, c, d - 1] * xb[:, 0, d - 1])
                g_conv_b[c] = g_h[:, c].sum()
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

    # Pack weights: magic, d, C_out, K, C
    magic = 0x564E4F43  # 'CONV' little-endian
    header = struct.pack("<5i", magic, d, C_OUT, K, C)
    body = (conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            fc_w.astype("<f4").tobytes() +
            fc_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-conv1d inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (uint8 0..16). Output: 1 byte class index. */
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
    if (nw < 20 || hd[0] != 0x564E4F43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C_out = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || K != 3 || C_out != 16 || C != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (C_out * K + C_out + C_out * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += C_out * K;
    const float *conv_b = p; p += C_out;
    const float *fc_w = p; p += C_out * C;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(C_out * d * sizeof(float));  // conv output (C_out, 64)
    float *pool = malloc(C_out * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize input to float[64]
        float in[64];
        for (int j = 0; j < d; j++) in[j] = xi[j] / 16.0f;

        // Conv1D: 16 filters, kernel 3, pad=1
        for (int c = 0; c < C_out; c++) {
            const float *w = conv_w + c * K;
            float b = conv_b[c];
            // position 0
            float v0 = in[0] * w[1] + in[1] * w[2] + b;
            h[c * d + 0] = v0 > 0 ? v0 : 0;
            // positions 1..62
            for (int j = 1; j < d - 1; j++) {
                float v = in[j-1] * w[0] + in[j] * w[1] + in[j+1] * w[2] + b;
                h[c * d + j] = v > 0 ? v : 0;
            }
            // position 63
            float v63 = in[d-2] * w[0] + in[d-1] * w[1] + b;
            h[c * d + d-1] = v63 > 0 ? v63 : 0;
        }

        // Global average pool
        for (int c = 0; c < C_out; c++) {
            float sum = 0;
            for (int j = 0; j < d; j++) sum += h[c * d + j];
            pool[c] = sum / d;
        }

        // FC
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            for (int u = 0; u < C_out; u++) sum += pool[u] * fc_w[u * C + c];
            logits[c] = sum;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(h); free(pool); free(logits);
    if (x) free(x);
    return 0;
}
```