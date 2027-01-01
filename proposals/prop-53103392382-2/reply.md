```hypothesis
Family: label-cnn1d. A shared byte embedding (256→8) followed by a 1D convolution (16 filters, kernel 3, padding 1), ReLU, global average pooling, and a linear layer. This captures local temporal patterns (spikes, level shifts, frequency changes) better than a linear model while staying tiny (~2.5k parameters). If dev accuracy does not exceed label-linear by ≥1 %, the approach fails.
```

```python
import json, math, struct, sys
import numpy as np

# Hyperparameters
E = 8          # embedding dimension
F = 16         # number of filters
K = 3          # kernel size
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 50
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N, d = X.shape
    C = card["classes"]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)

    # Initialize parameters
    emb = rng.uniform(-0.1, 0.1, (256, E)).astype(np.float32)
    conv_w = rng.uniform(-0.1, 0.1, (F, E, K)).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = rng.uniform(-0.1, 0.1, (C, F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)

    params = [emb, conv_w, conv_b, fc_w, fc_b]
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(x_batch):
        B = x_batch.shape[0]
        emb_seq = emb[x_batch]                     # (B, 64, E)
        padded = np.pad(emb_seq, ((0,0),(1,1),(0,0)), mode='constant')  # (B, 66, E)
        patches = np.lib.stride_tricks.sliding_window_view(padded, (K, E), axis=(1,2)).squeeze(2)  # (B, 64, K, E)
        conv_out = np.einsum('bike,fek->bif', patches, conv_w) + conv_b  # (B, 64, F)
        relu_out = np.maximum(conv_out, 0)
        pooled = relu_out.mean(axis=1)             # (B, F)
        logits = pooled @ fc_w.T + fc_b            # (B, C)
        cache = (x_batch, emb_seq, patches, conv_out, relu_out, pooled)
        return logits, cache

    def backward(cache, grad_logits):
        x_batch, emb_seq, patches, conv_out, relu_out, pooled = cache
        B = x_batch.shape[0]
        grad_fc_w = grad_logits.T @ pooled
        grad_fc_b = grad_logits.sum(axis=0)
        grad_pooled = grad_logits @ fc_w
        grad_relu = grad_pooled[:, None, :] / 64.0
        grad_conv = grad_relu * (conv_out > 0)
        grad_conv_w = np.einsum('bif,bike->fek', grad_conv, patches)
        grad_conv_b = grad_conv.sum(axis=(0,1))
        grad_patches = np.einsum('bif,fek->bike', grad_conv, conv_w)
        grad_padded = np.zeros((B, 66, E), np.float32)
        for i in range(64):
            grad_padded[:, i:i+K, :] += grad_patches[:, i, :, :]
        grad_emb_seq = grad_padded[:, 1:-1, :]
        grad_emb = np.zeros_like(emb)
        for b in range(B):
            for i in range(64):
                idx = x_batch[b, i]
                grad_emb[idx] += grad_emb_seq[b, i]
        grad_emb += L2 * emb
        grad_conv_w += L2 * conv_w
        grad_fc_w += L2 * fc_w
        return [grad_emb, grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

    for epoch in range(EPOCHS):
        order = rng.permutation(N)
        for s in range(0, N, BATCH):
            idx = order[s:s+BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            logits, cache = forward(x_batch)
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            grad_logits = probs.copy()
            grad_logits[np.arange(len(y_batch)), y_batch] -= 1.0
            grad_logits /= len(y_batch)
            grads = backward(cache, grad_logits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9**t)
                v_hat = v[i] / (1 - 0.999**t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    magic = 0x434E4E31  # "CNN1"
    out = struct.pack("<6i", magic, d, E, F, K, C)
    out += emb.astype("<f4").tobytes()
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
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 64 || C != 2 || E != 8 || F != 16 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 24
        + 256L * E * 4
        + (long)F * E * K * 4
        + (long)F * 4
        + (long)C * F * 4
        + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *conv_w = emb + 256 * E;
    const float *conv_b = conv_w + (long)F * E * K;
    const float *fc_w = conv_b + F;
    const float *fc_b = fc_w + (long)C * F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float emb_seq[64][8];
    float padded[66][8];
    float conv_out[64][16];
    float pooled[16];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Embedding lookup
        for (int t = 0; t < 64; t++) {
            const float *e = emb + xi[t] * E;
            for (int e_idx = 0; e_idx < E; e_idx++) emb_seq[t][e_idx] = e[e_idx];
        }

        // Pad with zeros
        for (int e_idx = 0; e_idx < E; e_idx++) {
            padded[0][e_idx] = 0.0f;
            padded[65][e_idx] = 0.0f;
        }
        for (int t = 0; t < 64; t++)
            for (int e_idx = 0; e_idx < E; e_idx++)
                padded[t+1][e_idx] = emb_seq[t][e_idx];

        // Convolution + ReLU
        for (int f = 0; f < F; f++) {
            const float *w = conv_w + f * E * K;
            float b = conv_b[f];
            for (int t = 0; t < 64; t++) {
                float sum = b;
                for (int kk = 0; kk < K; kk++) {
                    const float *wp = w + kk * E;
                    const float *inp = padded[t + kk];
                    for (int e_idx = 0; e_idx < E; e_idx++)
                        sum += inp[e_idx] * wp[e_idx];
                }
                conv_out[t][f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // Global average pooling
        for (int f = 0; f < F; f++) {
            float sum = 0.0f;
            for (int t = 0; t < 64; t++) sum += conv_out[t][f];
            pooled[f] = sum / 64.0f;
        }

        // Linear layer
        for (int c = 0; c < C; c++) {
            float sum = fc_b[c];
            const float *w = fc_w + c * F;
            for (int f = 0; f < F; f++) sum += pooled[f] * w[f];
            scores[c] = sum;
        }

        unsigned char best = 0;
        if (scores[1] > scores[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```