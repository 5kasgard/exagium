```hypothesis
Family: label-conv1d — a 1D convolutional net with shared byte embeddings (E=16), kernel-3 conv (H=32), ReLU, global average pooling, and linear output (65 classes).
Why: Shakespeare text has strong local n-gram statistics (e.g., "the", "ing", "tion"); weight-shared conv captures these position-invariantly, unlike the per-position linear model, while staying tiny (~8K params) and fast.
Failure signal: dev accuracy ≤ 0.3375 (linear's score) or Ir/item > 20000 (≈3× linear's cost).
```
```python
"""Conv1D family for next-character prediction: shared byte embeddings, 1D conv, ReLU, global avg pool, linear.
python3 -s -P train.py card.json train.in train.key weights.bin (deterministic: seed 1, single thread)"""
import json, math, struct, sys

import numpy as np

E, H, K = 16, 32, 3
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
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    # Parameters
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    fan_in = E * K
    W_conv = (rng.uniform(-1, 1, (H, E, K)) * math.sqrt(6.0 / fan_in)).astype(np.float32)
    b_conv = np.zeros(H, np.float32)
    W_out = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [emb, W_conv, b_conv, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    pad = K // 2

    def softmax_grad(logits, targets):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(targets)), targets] -= 1.0
        return (probs / len(targets)).astype(np.float32)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x_batch = X[idx]
            y_batch = y[idx]
            B = len(idx)

            # Forward
            x_emb = emb[x_batch]                     # (B, d, E)
            x_pad = np.pad(x_emb, ((0,0),(pad,pad),(0,0)), mode='constant')
            conv_out = np.zeros((B, d, H), np.float32)
            for i in range(d):
                window = x_pad[:, i:i+K, :]          # (B, K, E)
                conv_out[:, i, :] = np.einsum('bke,hek->bh', window, W_conv) + b_conv
            hidden = np.maximum(conv_out, 0)
            pooled = hidden.mean(axis=1)             # (B, H)
            logits = pooled @ W_out + b_out          # (B, C)

            # Backward
            g = softmax_grad(logits, y_batch)        # (B, C)
            grad_W_out = pooled.T @ g + L2 * W_out
            grad_b_out = g.sum(axis=0)
            dpooled = g @ W_out.T                    # (B, H)
            dhidden = dpooled[:, None, :] / d        # (B, d, H)
            dhidden *= (conv_out > 0)

            grad_W_conv = np.zeros_like(W_conv)
            for i in range(d):
                window = x_pad[:, i:i+K, :]
                grad_W_conv += np.einsum('bke,bh->hek', window, dhidden[:, i, :])
            grad_W_conv += L2 * W_conv
            grad_b_conv = dhidden.sum(axis=(0,1))

            dx_pad = np.zeros_like(x_pad)
            for i in range(d):
                dx_window = np.einsum('bh,hek->bke', dhidden[:, i, :], W_conv)
                dx_pad[:, i:i+K, :] += dx_window
            dx_emb = dx_pad[:, pad:pad+d, :]

            grad_emb = np.zeros_like(emb)
            np.add.at(grad_emb, x_batch.ravel(), dx_emb.reshape(-1, E))
            grad_emb += L2 * emb

            grads = [grad_emb, grad_W_conv, grad_b_conv, grad_W_out, grad_b_out]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export: magic, d, E, H, K, C; then emb[256,E], W_conv[H,K,E], b_conv[H], W_out[H,C], b_out[C]
    magic = 0x434F4E56  # "CONV"
    out = struct.pack("<6i", magic, d, E, H, K, C)
    out += emb.astype("<f4").tobytes()
    out += W_conv.transpose(0,2,1).astype("<f4").tobytes()  # store as H,K,E
    out += b_conv.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Conv1D for next-character prediction: ./infer weights.bin in.rec N */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (nw < 24 || hd[0] != 0x434F4E56) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], K = hd[4], C = hd[5];
    if (C < 1 || C > 256 || d != 16 || K != 3) { fprintf(stderr, "bad weights config\n"); return 3; }

    long expected = 24
        + 4L * 256 * E
        + 4L * H * K * E
        + 4L * H
        + 4L * H * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *W_conv = emb + 256 * E;
    const float *b_conv = W_conv + (long)H * K * E;
    const float *W_out = b_conv + H;
    const float *b_out = W_out + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *x_emb = malloc(sizeof(float) * d * E);
    float *hidden = malloc(sizeof(float) * d * H);
    float *pooled = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    int pad = K / 2;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int p = 0; p < d; p++) {
            const float *e = emb + (long)xi[p] * E;
            float *dst = x_emb + (long)p * E;
            memcpy(dst, e, sizeof(float) * E);
        }

        for (int p = 0; p < d; p++) {
            for (int h = 0; h < H; h++) {
                float acc = b_conv[h];
                for (int kk = 0; kk < K; kk++) {
                    int src_pos = p + kk - pad;
                    if (src_pos >= 0 && src_pos < d) {
                        const float *w = W_conv + ((long)h * K + kk) * E;
                        const float *xe = x_emb + (long)src_pos * E;
                        for (int e = 0; e < E; e++) acc += xe[e] * w[e];
                    }
                }
                hidden[(long)p * H + h] = acc > 0.0f ? acc : 0.0f;
            }
        }

        for (int h = 0; h < H; h++) {
            float sum = 0.0f;
            for (int p = 0; p < d; p++) sum += hidden[(long)p * H + h];
            pooled[h] = sum / d;
        }

        for (int c = 0; c < C; c++) {
            float acc = b_out[c];
            for (int h = 0; h < H; h++) acc += pooled[h] * W_out[(long)h * C + c];
            logits[c] = acc;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(x_emb); free(hidden); free(pooled); free(logits);
    return 0;
}
```