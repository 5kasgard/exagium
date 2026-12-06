```hypothesis
A 1D CNN with shared character embeddings and position-wise convolution captures local n-gram structure
and positional patterns better than fixed-order Kneser-Ney, while remaining tiny and fast. The model uses
a 256×E embedding, a single conv layer (kernel 3, F filters, ReLU), and a linear readout. If dev accuracy
is below 0.51, the capacity or optimization is insufficient for this task.
```

```python
import json, math, struct, sys

import numpy as np

# Fixed hyperparameters (chosen on tuning split offline)
E = 32          # embedding dimension
F = 64          # number of conv filters
K = 3           # kernel size
LR = 1e-3
L2 = 1e-4
BATCH = 128
SEED = 1
SAMPLES = 600000
MAX_EPOCHS = 20

MAGIC = 0x434E4E31  # 'CNN1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Xavier initialization
    embed = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    conv_w = (rng.uniform(-1, 1, (F, K, E)) * math.sqrt(6.0 / (K * E))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    conv_out_len = d - K + 1            # 14
    flat = F * conv_out_len             # 896
    lin_w = (rng.uniform(-1, 1, (C, flat)) * math.sqrt(6.0 / flat)).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [embed, conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # forward
            emb = embed[xb]                          # (bsz, d, E)
            # conv: valid, stride 1
            conv_pre = np.zeros((bsz, conv_out_len, F), np.float32)
            for p in range(conv_out_len):
                window = emb[:, p:p+K, :]            # (bsz, K, E)
                conv_pre[:, p, :] = np.einsum('bke,fke->bf', window, conv_w) + conv_b
            h = np.maximum(conv_pre, 0)              # ReLU
            flat_h = h.reshape(bsz, flat)
            logits = flat_h @ lin_w.T + lin_b        # (bsz, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bsz), yb] -= 1.0
            grad_logits = (probs / bsz).astype(np.float32)

            # backward
            grad_lin_w = grad_logits.T @ flat_h + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_flat_h = grad_logits @ lin_w
            grad_h = grad_flat_h.reshape(bsz, conv_out_len, F)
            grad_h[h <= 0] = 0.0                     # ReLU grad

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for p in range(conv_out_len):
                window = emb[:, p:p+K, :]            # (bsz, K, E)
                gh = grad_h[:, p, :]                 # (bsz, F)
                grad_conv_w += np.einsum('bf,bke->fke', gh, window)
                grad_conv_b += gh.sum(axis=0)

            grad_emb = np.zeros_like(emb)
            for p in range(conv_out_len):
                window = emb[:, p:p+K, :]
                gh = grad_h[:, p, :]
                # d(window) = gh @ conv_w   (bsz, K, E)
                grad_window = np.einsum('bf,fke->bke', gh, conv_w)
                for k in range(K):
                    grad_emb[:, p+k, :] += grad_window[:, k, :]

            # embedding gradient: scatter-add
            grad_embed = np.zeros_like(embed)
            np.add.at(grad_embed, xb, grad_emb)
            grad_embed += L2 * embed

            grads = [grad_embed, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    embed, conv_w, conv_b, lin_w, lin_b = params
    out = struct.pack("<6i", MAGIC, d, E, F, K, C)
    out += embed.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += lin_w.astype("<f4").tobytes()
    out += lin_b.astype("<f4").tobytes()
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
    int conv_out_len = d - K + 1;
    int flat = F * conv_out_len;
    long expected = 24L
        + 4L * (256L * E
        + (long)F * K * E
        + F
        + (long)C * flat
        + C);
    if (C < 1 || C > 256 || nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *embed = (const float *)(hd + 6);
    const float *conv_w = embed + 256L * E;
    const float *conv_b = conv_w + (long)F * K * E;
    const float *lin_w = conv_b + F;
    const float *lin_b = lin_w + (long)C * flat;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *emb_buf = malloc(sizeof(float) * d * E);
    float *conv_pre = malloc(sizeof(float) * conv_out_len * F);
    float *flat_h = malloc(sizeof(float) * flat);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embedding lookup
        for (int j = 0; j < d; j++) {
            const float *e = embed + (long)xi[j] * E;
            memcpy(emb_buf + (long)j * E, e, E * sizeof(float));
        }

        // conv + ReLU
        for (int p = 0; p < conv_out_len; p++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *w = conv_w + ((long)f * K + kk) * E;
                    const float *e = emb_buf + (long)(p + kk) * E;
                    for (int ee = 0; ee < E; ee++) sum += e[ee] * w[ee];
                }
                conv_pre[(long)p * F + f] = sum > 0.0f ? sum : 0.0f;
            }
        }

        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            const float *w = lin_w + (long)c * flat;
            for (int ff = 0; ff < flat; ff++) sum += conv_pre[ff] * w[ff];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```