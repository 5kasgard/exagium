```hypothesis
Family: anomconv – a tiny 1D convolution (8 filters, kernel 3) + global average pooling + linear head.
Why: The anomaly signal is a local temporal disturbance (spike, level shift, frequency change) in a 64-sample sinusoid.
A small conv layer can detect such local patterns with far fewer parameters than a full MLP, and global pooling makes it
translation-invariant. The whole model fits in a few KB and runs in ~2k instructions/item.
Failure mode: If dev accuracy is ≤0.9695 (linear baseline) or instructions exceed 5k, the family does not justify its complexity.
```

```python
"""anomconv: 1D conv (8 filters, kernel 3) + ReLU + global avg pool + linear.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

FILTERS = 8
KERNEL = 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
PAD = (KERNEL - 1) // 2  # 1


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
    d = X.shape[1]  # 64
    rng = np.random.default_rng(SEED)

    # per-position z-score normalization (like label-linear)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X.astype(np.float32) - mu) / sd)  # (n, d)

    # Parameters
    # conv_weight: (F, K)
    W_conv = (rng.uniform(-1, 1, (FILTERS, KERNEL)) * math.sqrt(6.0 / KERNEL)).astype(np.float32)
    b_conv = np.zeros(FILTERS, np.float32)
    # linear: (C, F)
    W_lin = (rng.uniform(-1, 1, (C, FILTERS)) * math.sqrt(6.0 / FILTERS)).astype(np.float32)
    b_lin = np.zeros(C, np.float32)

    params = [W_conv, b_conv, W_lin, b_lin]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]  # (B, d)
            yy = y[idx]
            B = x.shape[0]

            # Forward conv: (B, d, F)
            conv_out = np.zeros((B, d, FILTERS), np.float32)
            for f in range(FILTERS):
                for k in range(KERNEL):
                    pos = k - PAD
                    if pos < 0:
                        src = x[:, :d + pos]
                        dst = conv_out[:, -pos:, f]
                    elif pos > 0:
                        src = x[:, pos:]
                        dst = conv_out[:, :-pos, f]
                    else:
                        src = x
                        dst = conv_out[:, :, f]
                    dst += src * W_conv[f, k]
            conv_out += b_conv
            h = np.maximum(conv_out, 0)  # ReLU

            # Global average pooling over time -> (B, F)
            pool = h.mean(axis=1)

            # Linear logits
            logits = pool @ W_lin.T + b_lin  # (B, C)

            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_logits = (probs / B).astype(np.float32)  # (B, C)

            # Gradients
            grad_W_lin = grad_logits.T @ pool + L2 * W_lin  # (C, F)
            grad_b_lin = grad_logits.sum(axis=0)            # (C,)

            grad_pool = grad_logits @ W_lin                 # (B, F)
            grad_h = grad_pool[:, None, :] / d              # (B, 1, F) broadcast to (B, d, F)
            grad_h[h == 0] = 0  # ReLU mask

            grad_W_conv = np.zeros_like(W_conv)
            grad_b_conv = np.zeros_like(b_conv)
            for f in range(FILTERS):
                grad_b_conv[f] = grad_h[:, :, f].sum()
                for k in range(KERNEL):
                    pos = k - PAD
                    if pos < 0:
                        src = x[:, :d + pos]
                        gh = grad_h[:, -pos:, f]
                    elif pos > 0:
                        src = x[:, pos:]
                        gh = grad_h[:, :-pos, f]
                    else:
                        src = x
                        gh = grad_h[:, :, f]
                    grad_W_conv[f, k] = (src * gh).sum() + L2 * W_conv[f, k]

            grads = [grad_W_conv, grad_b_conv, grad_W_lin, grad_b_lin]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, C, F, K, mu[d], sd[d], W_conv[F*K], b_conv[F], W_lin[C*F], b_lin[C]
    magic = 0x414E4F43  # 'ANOC'
    header = struct.pack("<5i", magic, d, C, FILTERS, KERNEL)
    body = (mu.astype("<f4").tobytes() +
            sd.astype("<f4").tobytes() +
            W_conv.astype("<f4").tobytes() +
            b_conv.astype("<f4").tobytes() +
            W_lin.astype("<f4").tobytes() +
            b_lin.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* anomconv inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0 or 1). */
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wbuf;
    if (hd[0] != 0x414E4F43) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], C = hd[2], F = hd[3], K = hd[4];
    if (d != 64 || C != 2 || F != 8 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 20 + (size_t)d * 2 * 4 + (size_t)F * K * 4 + (size_t)F * 4 + (size_t)C * F * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *mu = (const float *)(wbuf + 20);
    const float *sd = mu + d;
    const float *W_conv = sd + d;
    const float *b_conv = W_conv + (size_t)F * K;
    const float *W_lin = b_conv + F;
    const float *b_lin = W_lin + (size_t)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(d * sizeof(float));
    float *conv_out = malloc(d * F * sizeof(float));
    float *pool = malloc(F * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Normalize
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];

        // Conv + ReLU
        for (int f = 0; f < F; f++) {
            for (int t = 0; t < d; t++) {
                float acc = b_conv[f];
                for (int kk = 0; kk < K; kk++) {
                    int pos = t + kk - 1; // PAD=1
                    if (pos >= 0 && pos < d) acc += xn[pos] * W_conv[f * K + kk];
                }
                conv_out[t * F + f] = acc > 0 ? acc : 0;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0;
            for (int t = 0; t < d; t++) sum += conv_out[t * F + f];
            pool[f] = sum / d;
        }

        // Linear
        for (int c = 0; c < C; c++) {
            float acc = b_lin[c];
            for (int f = 0; f < F; f++) acc += pool[f] * W_lin[c * F + f];
            logits[c] = acc;
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```