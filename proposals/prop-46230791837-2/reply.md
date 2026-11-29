```hypothesis
Family: label-emb16 — embedding MLP with shared byte embeddings and positional embeddings.
Why: One-hot linear (label-linear) ignores byte similarities; learned embeddings let 'a'/'b' share stats and positions learn distinct roles. 16×256 one-hot → 4096 dims; with D=32 embeddings we get 512-d concat → 128 ReLU → 65 classes (~83k params vs 266k), faster inference and better generalization on character-level language.
Fail signal: dev accuracy ≤ 0.3375 (label-linear) or inference > 1500 ns/item.
```
```python
"""label-emb16: embedding MLP for 16-byte categorical context.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Architecture: byte_emb[256,D] + pos_emb[16,D] → concat(16*D) → ReLU(H) → logits(C).
Exported binary: magic 0x454D4231, d=16, D, H, C; then float32 arrays in order:
byte_emb[256*D], pos_emb[16*D], W1[16*D*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

D, H = 32, 128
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
    assert d == 16

    rng = np.random.default_rng(SEED)
    # init embeddings
    byte_emb = (rng.normal(0, 0.1, (256, D))).astype(np.float32)
    pos_emb = (rng.normal(0, 0.1, (d, D))).astype(np.float32)
    # init MLP
    W1 = (rng.uniform(-1, 1, (d * D, H)) * math.sqrt(6.0 / (d * D))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [byte_emb, pos_emb, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 16)
            yy = y[idx]          # (B,)
            B = xb.shape[0]

            # forward: embeddings
            # byte_emb[xb] -> (B, 16, D)
            be = byte_emb[xb]                    # (B, 16, D)
            pe = pos_emb[None, :, :]             # (1, 16, D)
            emb = be + pe                        # (B, 16, D)
            flat = emb.reshape(B, d * D)         # (B, 512)

            # hidden
            h_pre = flat @ W1 + b1               # (B, H)
            h = np.maximum(h_pre, 0)             # ReLU

            # output
            logits = h @ W2 + b2                 # (B, C)

            # softmax + cross-entropy gradient
            logits = logits - logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yy] -= 1.0
            grad_out = (probs / B).astype(np.float32)   # (B, C)

            # backprop
            grad_W2 = h.T @ grad_out + L2 * W2
            grad_b2 = grad_out.sum(axis=0)
            grad_h = grad_out @ W2.T
            grad_h[h_pre <= 0] = 0.0
            grad_W1 = flat.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(axis=0)
            grad_flat = grad_h @ W1.T                # (B, 512)
            grad_emb = grad_flat.reshape(B, d, D)    # (B, 16, D)

            # accumulate embedding grads
            grad_byte_emb = np.zeros_like(byte_emb)
            np.add.at(grad_byte_emb, xb.reshape(-1), grad_emb.reshape(-1, D))
            grad_byte_emb += L2 * byte_emb
            grad_pos_emb = grad_emb.sum(axis=0) + L2 * pos_emb

            grads = [grad_byte_emb, grad_pos_emb, grad_W1, grad_b1, grad_W2, grad_b2]

            # Adam update
            t = 0
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                t += 1
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # magic, d, D, H, C
    header = struct.pack("<5i", 0x454D4231, d, D, H, C)
    body = bytearray()
    body += byte_emb.astype("<f4").tobytes()
    body += pos_emb.astype("<f4").tobytes()
    body += W1.astype("<f4").tobytes()
    body += b1.astype("<f4").tobytes()
    body += W2.astype("<f4").tobytes()
    body += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-emb16 inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte class index (0..64).
 * Weights format (little-endian):
 *   int32 magic=0x454D4231, d=16, D, H, C
 *   float32 byte_emb[256*D], pos_emb[d*D], W1[d*D*H], b1[H], W2[H*C], b2[C] */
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
    if (nw < 20 || hd[0] != 0x454D4231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C < 1 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L
        + 4L * (256L * D + d * D + d * D * H + H + H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *byte_emb = (const float *)(hd + 5);
    const float *pos_emb = byte_emb + 256 * D;
    const float *W1 = pos_emb + d * D;
    const float *b1 = W1 + d * D * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = (float *)malloc(sizeof(float) * H);
    float *logits = (float *)malloc(sizeof(float) * C);
    float *emb_concat = (float *)malloc(sizeof(float) * d * D);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embed: byte_emb[x[j]] + pos_emb[j] for j=0..15
        for (int j = 0; j < d; j++) {
            const float *be = byte_emb + xi[j] * D;
            const float *pe = pos_emb + j * D;
            float *dst = emb_concat + j * D;
            for (int dd = 0; dd < D; dd++) dst[dd] = be[dd] + pe[dd];
        }

        // hidden = ReLU(emb_concat @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int k = 0; k < d * D; k++) sum += emb_concat[k] * W1[k * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[h * C + c];
            logits[c] = sum;
        }

        // argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(hidden); free(logits); free(emb_concat);
    return 0;
}
```