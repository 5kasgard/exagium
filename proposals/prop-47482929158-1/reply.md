```hypothesis
Family: label-cnn, a 1D convolutional network over learned byte embeddings with global max pooling.
Why: The 16-byte context benefits from local pattern detection (n-grams) with parameter sharing across positions; convolutions capture this efficiently while pooling gives position invariance for longer-range dependencies. The model is larger than linear but still small enough for fast inference.
Failure: If dev accuracy does not exceed 0.5157 (the label-kn baseline) the family does not justify its added complexity.
```

```python
import json, math, struct, sys
import numpy as np

EMBED_DIM = 32
CONV_FILTERS = 64
KERNEL_SIZE = 3
LR = 1e-3
BATCH = 64
EPOCHS = 20
SEED = 1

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
    d = card["input"]["bytes"]
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    embed = rng.normal(0, 0.01, (256, EMBED_DIM)).astype(np.float32)
    conv_w = rng.normal(0, math.sqrt(2.0 / (EMBED_DIM * KERNEL_SIZE)), (CONV_FILTERS, EMBED_DIM, KERNEL_SIZE)).astype(np.float32)
    conv_b = np.zeros(CONV_FILTERS, dtype=np.float32)
    linear_w = rng.normal(0, math.sqrt(2.0 / CONV_FILTERS), (C, CONV_FILTERS)).astype(np.float32)
    linear_b = np.zeros(C, dtype=np.float32)

    params = [embed, conv_w, conv_b, linear_w, linear_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_bytes[idx]
            yy = y[idx]
            B = x.shape[0]

            emb = embed[x]  # (B, d, EMBED_DIM)
            pad = KERNEL_SIZE // 2
            emb_pad = np.pad(emb, ((0, 0), (pad, pad), (0, 0)), mode='constant')

            conv_out = np.zeros((B, d, CONV_FILTERS), dtype=np.float32)
            for f in range(CONV_FILTERS):
                for k in range(KERNEL_SIZE):
                    conv_out[:, :, f] += emb_pad[:, k:k + d, :] @ conv_w[f, :, k]
            conv_out += conv_b
            relu_out = np.maximum(conv_out, 0)

            pooled = np.max(relu_out, axis=1)  # (B, CONV_FILTERS)

            logits = pooled @ linear_w.T + linear_b

            logits_max = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)

            grad_logits = probs
            grad_logits[np.arange(B), yy] -= 1.0
            grad_logits /= B

            grad_linear_w = grad_logits.T @ pooled
            grad_linear_b = np.sum(grad_logits, axis=0)
            grad_pooled = grad_logits @ linear_w

            argmax = np.argmax(relu_out, axis=1)
            grad_relu_out = np.zeros_like(relu_out)
            for b in range(B):
                for f in range(CONV_FILTERS):
                    grad_relu_out[b, argmax[b, f], f] = grad_pooled[b, f]

            grad_conv_out = grad_relu_out * (conv_out > 0)

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.sum(grad_conv_out, axis=(0, 1))
            grad_emb_pad = np.zeros_like(emb_pad)
            for f in range(CONV_FILTERS):
                for k in range(KERNEL_SIZE):
                    grad_conv_w[f, :, k] = emb_pad[:, k:k + d, :].transpose(0, 2, 1) @ grad_conv_out[:, :, f]
                    grad_emb_pad[:, k:k + d, :] += grad_conv_out[:, :, f][:, :, None] * conv_w[f, :, k][None, None, :]

            grad_emb = grad_emb_pad[:, pad:pad + d, :]
            grad_embed = np.zeros_like(embed)
            np.add.at(grad_embed, x.reshape(-1), grad_emb.reshape(-1, EMBED_DIM))

            grads = [grad_embed, grad_conv_w, grad_conv_b, grad_linear_w, grad_linear_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    magic = 0x434E4E31
    out = struct.pack("<6i", magic, EMBED_DIM, CONV_FILTERS, KERNEL_SIZE, C, d)
    out += embed.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += linear_w.astype("<f4").tobytes()
    out += linear_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int EMBED_DIM = hd[1], CONV_FILTERS = hd[2], KERNEL_SIZE = hd[3], C = hd[4], d = hd[5];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }
    int pad = KERNEL_SIZE / 2;
    long expected = 24
        + 256L * EMBED_DIM * 4
        + (long)CONV_FILTERS * EMBED_DIM * KERNEL_SIZE * 4
        + CONV_FILTERS * 4
        + (long)C * CONV_FILTERS * 4
        + C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = (const float *)(hd + 6);
    const float *conv_w = embed + 256L * EMBED_DIM;
    const float *conv_b = conv_w + (long)CONV_FILTERS * EMBED_DIM * KERNEL_SIZE;
    const float *linear_w = conv_b + CONV_FILTERS;
    const float *linear_b = linear_w + (long)C * CONV_FILTERS;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *emb_buf = malloc(d * EMBED_DIM * sizeof(float));
    float *conv_out = malloc(d * CONV_FILTERS * sizeof(float));
    float *pooled = malloc(CONV_FILTERS * sizeof(float));
    float *logits = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int p = 0; p < d; p++) {
            const float *e = embed + xi[p] * EMBED_DIM;
            memcpy(emb_buf + p * EMBED_DIM, e, EMBED_DIM * sizeof(float));
        }

        for (int p = 0; p < d; p++) {
            for (int f = 0; f < CONV_FILTERS; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < KERNEL_SIZE; kk++) {
                    int src = p + kk - pad;
                    if (src >= 0 && src < d) {
                        const float *w = conv_w + (f * EMBED_DIM + 0) * KERNEL_SIZE + kk;
                        const float *e = emb_buf + src * EMBED_DIM;
                        for (int ed = 0; ed < EMBED_DIM; ed++) sum += e[ed] * w[ed * KERNEL_SIZE];
                    }
                }
                conv_out[p * CONV_FILTERS + f] = sum > 0 ? sum : 0;
            }
        }

        for (int f = 0; f < CONV_FILTERS; f++) {
            float maxv = -1e30f;
            for (int p = 0; p < d; p++) {
                float v = conv_out[p * CONV_FILTERS + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        for (int c = 0; c < C; c++) {
            float sum = linear_b[c];
            for (int f = 0; f < CONV_FILTERS; f++) sum += pooled[f] * linear_w[c * CONV_FILTERS + f];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```