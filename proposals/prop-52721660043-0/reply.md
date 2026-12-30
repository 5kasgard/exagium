```hypothesis
A tiny 1D convolutional network (8 filters, kernel 5, global max pooling, linear) captures local anomalies (spikes, frequency changes) and global shifts better than per-byte linear models, while adding only ~66 parameters and ~3k FLOPs per item. If dev accuracy does not exceed label-linear by at least 0.5%, the model is too weak for this signal.
```

```python
"""anoconv: tiny 1D conv + global max pool + linear for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights format (little-endian):
  magic 0x414E4F43 ("ANOC"), d=64, C=2, F=8, K=5
  float32 conv_w[F][K], conv_b[F], lin_w[F][C], lin_b[C]"""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F, K = 8, 5          # 8 filters, kernel 5
PAD = K // 2         # padding to keep length 64


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def byte_to_float(b):
    # inverse of (x+4)/8*255 rounded/clipped
    return (b.astype(np.float32) / 255.0) * 8.0 - 4.0


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    C = card["classes"]
    assert C == 2

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    # convert to float [-4,4]
    X = byte_to_float(X_bytes)          # (n, 64)
    X = X[:, :, None]                   # (n, 64, 1) for conv1d

    rng = np.random.default_rng(SEED)
    # He init for ReLU
    conv_w = rng.normal(0, math.sqrt(2.0 / K), size=(F, K)).astype(np.float32)  # (F, K)
    conv_b = np.zeros(F, np.float32)
    lin_w = rng.normal(0, math.sqrt(2.0 / F), size=(F, C)).astype(np.float32)   # (F, C)
    lin_b = np.zeros(C, np.float32)

    params = [conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def conv1d(x, w, b):
        # x: (B, 64, 1), w: (F, K), b: (F,) -> (B, 64, F)
        B = x.shape[0]
        x_pad = np.pad(x, ((0, 0), (PAD, PAD), (0, 0)), mode='constant')
        out = np.zeros((B, 64, F), np.float32)
        for f in range(F):
            for t in range(64):
                out[:, t, f] = (x_pad[:, t:t+K, 0] * w[f]).sum(axis=1) + b[f]
        return out

    def forward(x):
        h = conv1d(x, conv_w, conv_b)          # (B, 64, F)
        h = np.maximum(h, 0)                    # ReLU
        h = h.max(axis=1)                       # global max pool -> (B, F)
        logits = h @ lin_w + lin_b              # (B, C)
        return logits, h

    def softmax_grad(logits, y_idx):
        # logits (B, C), y_idx (B,)
        B = logits.shape[0]
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_idx] -= 1.0
        return probs / B

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, h = forward(xb)
            g = softmax_grad(logits, yb)                 # (B, C)
            # lin grad
            g_lin_w = h.T @ g + L2 * lin_w               # (F, C)
            g_lin_b = g.sum(axis=0)                      # (C,)
            # backprop through max pool + ReLU + conv
            g_h = g @ lin_w.T                            # (B, F)
            # max pool gradient: route to max positions
            h_pre = conv1d(xb, conv_w, conv_b)           # (B, 64, F)
            mask = (h_pre == h[:, None, :]) & (h_pre > 0)  # (B, 64, F)
            g_h_pre = np.zeros_like(h_pre)
            for b in range(xb.shape[0]):
                for f in range(F):
                    max_pos = np.argmax(h_pre[b, :, f])
                    g_h_pre[b, max_pos, f] = g_h[b, f]
            # conv grad
            g_conv_w = np.zeros_like(conv_w)
            g_conv_b = np.zeros_like(conv_b)
            xb_pad = np.pad(xb, ((0, 0), (PAD, PAD), (0, 0)), mode='constant')
            for f in range(F):
                for k in range(K):
                    g_conv_w[f, k] = (xb_pad[:, k:k+64, 0] * g_h_pre[:, :, f]).sum() + L2 * conv_w[f, k]
                g_conv_b[f] = g_h_pre[:, :, f].sum()
            grads = [g_conv_w, g_conv_b, g_lin_w, g_lin_b]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x414E4F43  # "ANOC"
    blob = struct.pack("<5i", magic, d, C, F, K)
    blob += conv_w.astype("<f4").tobytes()
    blob += conv_b.astype("<f4").tobytes()
    blob += lin_w.astype("<f4").tobytes()
    blob += lin_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(blob)


if __name__ == "__main__":
    main()
```

```c
/* anoconv infer: ./infer weights.bin in.rec N
 * 1D conv (8 filters, kernel 5, pad 2) -> ReLU -> global max pool -> linear (2 classes).
 * Weights: magic 0x414E4F43, d, C, F, K; float32 conv_w[F][K], conv_b[F], lin_w[F][C], lin_b[C]. */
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
    if (nw < 20 || hd[0] != 0x414E4F43) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 5) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20 + 4L * (F * K + F + F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += F * K;
    const float *conv_b = p; p += F;
    const float *lin_w  = p; p += F * C;
    const float *lin_b  = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xpad = malloc((d + 4) * sizeof(float));   // 64 + 2*pad = 68
    float *conv_out = malloc(d * F * sizeof(float)); // 64 * 8
    float *pool_max = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // byte to float [-4,4]
        for (int t = 0; t < d; t++)
            xpad[t + 2] = (xi[t] / 255.0f) * 8.0f - 4.0f;
        xpad[0] = xpad[1] = 0.0f;
        xpad[d + 2] = xpad[d + 3] = 0.0f;

        // conv1d + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * K;
            float b = conv_b[f];
            for (int t = 0; t < d; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++)
                    sum += xpad[t + kk] * w[kk];
                conv_out[t * F + f] = sum > 0 ? sum : 0.0f;
            }
        }

        // global max pool
        for (int f = 0; f < F; f++) {
            float m = conv_out[f];
            for (int t = 1; t < d; t++) {
                float v = conv_out[t * F + f];
                if (v > m) m = v;
            }
            pool_max[f] = m;
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++)
                sum += pool_max[f] * lin_w[f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```