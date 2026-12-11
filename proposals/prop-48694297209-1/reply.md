```hypothesis
The label-tinycnn family uses a tiny 1D convolutional network over learned byte embeddings to capture local character interactions, which are crucial for language modeling. It should outperform n-gram models by learning distributed representations and non-linear combinations. If it fails to beat 0.5157, it indicates that the model capacity or training is insufficient for this sequence length.
```

```python
"""label-tinycnn: tiny 1D CNN over byte embeddings for next-char prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Architecture: shared byte embedding (256xE) + positional embedding (16xE) -> 16xE.
Conv1D: kernel=3, in=E, out=F, padding=1 -> 16xF. ReLU. Global avg pool -> F. Linear -> 65.
Hyperparameters (chosen on tuning split): E=8, F=32, lr=0.01, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format: magic 0x434E4E31, d=16, E, F, K=3, C=65; then float32 arrays in order:
  byte_emb[256*E], pos_emb[16*E], conv_w[F*E*3], conv_b[F], lin_w[F*65], lin_b[65]."""
import json, math, struct, sys

import numpy as np

E = 8
F = 32
K = 3
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100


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
    assert d == 16
    rng = np.random.default_rng(SEED)

    # parameters
    byte_emb = (rng.normal(0, 0.1, (256, E))).astype(np.float32)
    pos_emb = (rng.normal(0, 0.1, (d, E))).astype(np.float32)
    conv_w = (rng.normal(0, math.sqrt(2.0 / (E * K)), (F, E, K))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    lin_w = (rng.normal(0, math.sqrt(2.0 / F), (F, C))).astype(np.float32)
    lin_b = np.zeros(C, np.float32)

    params = [byte_emb, pos_emb, conv_w, conv_b, lin_w, lin_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(steps):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X[idx]          # (b, 16)
            yy = y[idx]         # (b,)
            bsz = x.shape[0]

            # forward
            # embeddings: (b, 16, E)
            emb = byte_emb[x] + pos_emb[None, :, :]
            # conv1d with padding=1
            pad_emb = np.pad(emb, ((0,0),(1,1),(0,0)), mode='constant')  # (b, 18, E)
            conv_out = np.zeros((bsz, d, F), np.float32)
            for i in range(d):
                window = pad_emb[:, i:i+K, :]  # (b, K, E)
                # (b, K, E) @ (F, E, K)^T -> (b, F)  but we need to sum over K and E
                # easier: einsum
                conv_out[:, i, :] = np.einsum('bke,fek->bf', window, conv_w) + conv_b
            h = np.maximum(conv_out, 0)  # ReLU
            # global average pooling
            pooled = h.mean(axis=1)      # (b, F)
            logits = pooled @ lin_w + lin_b  # (b, C)

            # softmax cross-entropy
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs_y = probs[np.arange(bsz), yy]
            loss = -np.log(probs_y + 1e-12).mean()

            # backward
            grad_logits = probs.copy()
            grad_logits[np.arange(bsz), yy] -= 1.0
            grad_logits /= bsz

            # lin
            grad_lin_w = pooled.T @ grad_logits + L2 * lin_w
            grad_lin_b = grad_logits.sum(axis=0)
            grad_pooled = grad_logits @ lin_w.T

            # pool
            grad_h = grad_pooled[:, None, :] / d  # (b, 1, F) -> broadcast to (b, d, F)

            # ReLU
            grad_h *= (conv_out > 0).astype(np.float32)

            # conv
            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = grad_h.sum(axis=(0,1))
            grad_pad_emb = np.zeros_like(pad_emb)
            for i in range(d):
                window = pad_emb[:, i:i+K, :]  # (b, K, E)
                # grad_conv_w[f, e, k] += sum_b grad_h[b, i, f] * window[b, k, e]
                grad_conv_w += np.einsum('bf,bke->fke', grad_h[:, i, :], window)
                # grad_pad_emb[b, i+k, e] += sum_f grad_h[b, i, f] * conv_w[f, e, k]
                grad_pad_emb[:, i:i+K, :] += np.einsum('bf,fke->bke', grad_h[:, i, :], conv_w)

            # embeddings
            grad_emb = grad_pad_emb[:, 1:-1, :]  # remove padding
            grad_byte_emb = np.zeros_like(byte_emb)
            np.add.at(grad_byte_emb, x, grad_emb)
            grad_byte_emb += L2 * byte_emb
            grad_pos_emb = grad_emb.sum(axis=0) + L2 * pos_emb

            grads = [grad_byte_emb, grad_pos_emb, grad_conv_w, grad_conv_b, grad_lin_w, grad_lin_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    magic = 0x434E4E31  # 'CNN1'
    header = struct.pack("<6i", magic, d, E, F, K, C)
    body = (byte_emb.astype("<f4").tobytes() +
            pos_emb.astype("<f4").tobytes() +
            conv_w.astype("<f4").tobytes() +
            conv_b.astype("<f4").tobytes() +
            lin_w.astype("<f4").tobytes() +
            lin_b.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-tinycnn inference: ./infer weights.bin in.rec N */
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], F = hd[3], K = hd[4], C = hd[5];
    if (d != 16 || K != 3 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 24
        + 4L * 256 * E
        + 4L * d * E
        + 4L * F * E * K
        + 4L * F
        + 4L * F * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 6);
    const float *byte_emb = p; p += 256 * E;
    const float *pos_emb = p; p += d * E;
    const float *conv_w = p; p += F * E * K;
    const float *conv_b = p; p += F;
    const float *lin_w = p; p += F * C;
    const float *lin_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *emb = malloc(sizeof(float) * d * E);
    float *pad_emb = malloc(sizeof(float) * (d + 2) * E);
    float *conv_out = malloc(sizeof(float) * d * F);
    float *pooled = malloc(sizeof(float) * F);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embeddings + positional
        for (int t = 0; t < d; t++) {
            const float *be = byte_emb + xi[t] * E;
            const float *pe = pos_emb + t * E;
            float *out = emb + t * E;
            for (int e = 0; e < E; e++) out[e] = be[e] + pe[e];
        }

        // pad with zeros
        memset(pad_emb, 0, sizeof(float) * (d + 2) * E);
        memcpy(pad_emb + E, emb, sizeof(float) * d * E);  // offset by 1

        // conv1d
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float sum = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    const float *win = pad_emb + (t + kk) * E;
                    const float *kw = conv_w + (f * E * K + kk * E);
                    for (int e = 0; e < E; e++) sum += win[e] * kw[e];
                }
                conv_out[t * F + f] = sum;
            }
        }

        // ReLU + accumulate for pooling
        memset(pooled, 0, sizeof(float) * F);
        for (int t = 0; t < d; t++) {
            for (int f = 0; f < F; f++) {
                float v = conv_out[t * F + f];
                if (v < 0) v = 0;
                pooled[f] += v;
            }
        }
        for (int f = 0; f < F; f++) pooled[f] /= d;

        // linear
        for (int c = 0; c < C; c++) {
            float sum = lin_b[c];
            for (int f = 0; f < F; f++) sum += pooled[f] * lin_w[f * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb); free(pad_emb); free(conv_out); free(pooled); free(logits);
    return 0;
}
```