```hypothesis
Family: label-charconv. A small 1D convolutional network over learned byte embeddings (embedding dim 32, 64 filters of kernel size 3, global max pooling, linear output). This captures local n-gram statistics like Kneser-Ney but learns distributed representations that generalize to unseen contexts, potentially surpassing label-kn's 0.5157 accuracy. Failure: dev accuracy ≤ 0.5157 or inference cost > 20k instructions/item.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters
E = 32          # embedding dimension
K = 3           # kernel size
F = 64          # number of filters
SEED = 1
LR = 1e-3
L2 = 1e-5
BATCH = 256
EPOCHS = 20

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 16 and C == 65

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    embed = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    conv_w = (rng.normal(0, 0.01, (F, E, K))).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    fc_w = (rng.normal(0, 0.01, (C, F))).astype(np.float32)
    fc_b = np.zeros(C, dtype=np.float32)

    params = [embed, conv_w, conv_b, fc_w, fc_b]
    state_m = [np.zeros_like(p) for p in params]
    state_v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    n = X.shape[0]
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x = X[idx]
            yy = y[idx]
            B = x.shape[0]

            # Forward
            emb = embed[x]                     # (B, 16, E)
            conv_out = np.zeros((B, 14, F), dtype=np.float32)
            for f in range(F):
                w0, w1, w2 = conv_w[f, :, 0], conv_w[f, :, 1], conv_w[f, :, 2]
                conv_out[:, :, f] = (emb[:, 0:14] @ w0 +
                                     emb[:, 1:15] @ w1 +
                                     emb[:, 2:16] @ w2) + conv_b[f]
            conv_out = np.maximum(conv_out, 0)
            pooled = np.max(conv_out, axis=1)               # (B, F)
            logits = pooled @ fc_w.T + fc_b                 # (B, C)

            # Softmax loss gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs
            grad_logits[np.arange(B), yy] -= 1.0
            grad_logits /= B

            # Backprop
            grad_fc_w = grad_logits.T @ pooled
            grad_fc_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ fc_w                # (B, F)

            # Max pool gradient
            max_idx = np.argmax(conv_out, axis=1)           # (B, F)
            grad_conv_out = np.zeros_like(conv_out)
            for b in range(B):
                for f in range(F):
                    grad_conv_out[b, max_idx[b, f], f] = grad_pooled[b, f]

            # ReLU gradient
            grad_conv_out[conv_out <= 0] = 0

            # Convolution gradients
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            grad_emb = np.zeros_like(emb)

            for f in range(F):
                g = grad_conv_out[:, :, f]                  # (B, 14)
                grad_conv_b[f] = g.sum()
                grad_conv_w[f, :, 0] = (emb[:, 0:14].transpose(0,2,1) @ g).sum(axis=0)
                grad_conv_w[f, :, 1] = (emb[:, 1:15].transpose(0,2,1) @ g).sum(axis=0)
                grad_conv_w[f, :, 2] = (emb[:, 2:16].transpose(0,2,1) @ g).sum(axis=0)
                grad_emb[:, 0:14] += g[:, :, None] * conv_w[f, :, 0]
                grad_emb[:, 1:15] += g[:, :, None] * conv_w[f, :, 1]
                grad_emb[:, 2:16] += g[:, :, None] * conv_w[f, :, 2]

            # Embedding gradient
            grad_embed = np.zeros_like(embed)
            np.add.at(grad_embed, x, grad_emb)

            # L2 regularization
            grad_embed += L2 * embed
            grad_conv_w += L2 * conv_w
            grad_conv_b += L2 * conv_b
            grad_fc_w += L2 * fc_w
            grad_fc_b += L2 * fc_b

            # Adam update
            grads = [grad_embed, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state_m[i], state_v[i]
                m *= beta1; m += (1 - beta1) * gr
                v *= beta2; v += (1 - beta2) * gr * gr
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Export weights
    header = struct.pack("<6i", 0x434F4E56, d, E, K, F, C)
    out = header
    out += embed.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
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
    if (nw < 24 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], E = hd[2], K = hd[3], F = hd[4], C = hd[5];
    if (d != 16 || K != 3 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 24 + 4L * (256L * E + (long)F * E * K + F + (long)C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *embed = (const float *)(hd + 6);
    const float *conv_w = embed + 256L * E;
    const float *conv_b = conv_w + (long)F * E * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *emb = malloc(sizeof(float) * 16 * E);
    float *conv_out = malloc(sizeof(float) * 14 * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            const float *e = embed + (long)xi[j] * E;
            memcpy(emb + j * E, e, E * sizeof(float));
        }

        for (int f = 0; f < F; f++) {
            const float *wf = conv_w + (long)f * E * K;
            const float *w0 = wf;
            const float *w1 = wf + E;
            const float *w2 = wf + 2 * E;
            float b = conv_b[f];
            for (int p = 0; p < 14; p++) {
                float sum = b;
                const float *e0 = emb + p * E;
                const float *e1 = emb + (p+1) * E;
                const float *e2 = emb + (p+2) * E;
                for (int e = 0; e < E; e++) {
                    sum += e0[e] * w0[e] + e1[e] * w1[e] + e2[e] * w2[e];
                }
                conv_out[p * F + f] = sum > 0 ? sum : 0;
            }
        }

        for (int f = 0; f < F; f++) {
            float maxv = conv_out[f];
            for (int p = 1; p < 14; p++) {
                float v = conv_out[p * F + f];
                if (v > maxv) maxv = v;
            }
            pooled[f] = maxv;
        }

        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            const float *w = fc_w + (long)c * F;
            for (int f = 0; f < F; f++) {
                sum += pooled[f] * w[f];
            }
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    free(emb);
    free(conv_out);
    free(pooled);
    free(logits);
    return 0;
}
```