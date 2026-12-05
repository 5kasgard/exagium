```hypothesis
The factorized linear model (label-fact) reduces the first-layer parameters by 10x via low-rank position-specific embeddings (token + positional), preserving the fast table-lookup inference of label-linear while improving generalization. It should beat label-kn (0.5157) because the shared token embedding captures character similarities and the positional embeddings retain order information. If it fails to exceed 0.5157, the rank-16 factorization is too restrictive for this task.
```
```python
"""Factorized linear model for next-byte prediction (label-fact).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Learns token embeddings (256xD), positional embeddings (16xD), and per-position projection matrices (DxH).
Exports as precomputed tables identical to label-linear layout but with magic 0x46414354.
D=16, H=64, Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n))."""
import json, math, struct, sys

import numpy as np

D = 16
H = 64
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x46414354  # 'FACT'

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
    d = X.shape[1]          # 16
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    token_emb = (rng.normal(0, 0.01, (256, D))).astype(np.float32)
    pos_emb   = (rng.normal(0, 0.01, (d, D))).astype(np.float32)
    W1_list   = [(rng.normal(0, math.sqrt(2.0/D), (D, H))).astype(np.float32) for _ in range(d)]
    b1        = np.zeros(H, np.float32)
    W2        = (rng.normal(0, math.sqrt(2.0/H), (H, C))).astype(np.float32)
    b2        = np.zeros(C, np.float32)

    params = [token_emb, pos_emb] + W1_list + [b1, W2, b2]
    state  = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(yb)

            # Forward
            hidden = np.zeros((B, H), np.float32)
            for j in range(d):
                emb = token_emb[xb[:, j]] + pos_emb[j]   # (B, D)
                hidden += emb @ W1_list[j]
            hidden += b1
            hidden_relu = np.maximum(hidden, 0)
            logits = hidden_relu @ W2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # Loss gradient
            grad_logits = probs
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B

            # Backward
            grad_W2 = hidden_relu.T @ grad_logits
            grad_b2 = grad_logits.sum(axis=0)
            grad_hidden_relu = grad_logits @ W2.T
            grad_hidden = grad_hidden_relu * (hidden > 0)
            grad_b1 = grad_hidden.sum(axis=0)

            grad_W1_list = []
            grad_token_emb = np.zeros_like(token_emb)
            grad_pos_emb   = np.zeros_like(pos_emb)

            for j in range(d):
                emb = token_emb[xb[:, j]] + pos_emb[j]   # (B, D)
                grad_W1_j = emb.T @ grad_hidden
                grad_W1_list.append(grad_W1_j.astype(np.float32))

                grad_emb = grad_hidden @ W1_list[j].T    # (B, D)
                np.add.at(grad_token_emb, xb[:, j], grad_emb)
                grad_pos_emb[j] += grad_emb.sum(axis=0)

            # L2 regularization
            for p in params:
                if p is not b1 and p is not b2:
                    p += 0  # dummy to avoid unused warning
            grad_W2 += L2 * W2
            for j in range(d):
                grad_W1_list[j] += L2 * W1_list[j]
            grad_token_emb += L2 * token_emb
            grad_pos_emb   += L2 * pos_emb

            # Adam update
            grads = [grad_token_emb, grad_pos_emb] + grad_W1_list + [grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Precompute inference tables T[d, 256, H]
    T = np.zeros((d, 256, H), np.float32)
    for j in range(d):
        for b in range(256):
            T[j, b] = (token_emb[b] + pos_emb[j]) @ W1_list[j]

    # Write weights
    out = struct.pack("<4i", MAGIC, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorized linear model (label-fact) inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class.
 * Weights format: magic 0x46414354, int32 d, H, C; float32 T[d][256][H], b1[H], W2[H][C], b2[C]. */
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
    if (nw < 16 || hd[0] != 0x46414354) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad class count\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H);
    float *sc  = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int h = 0; h < H; h++) acc[h] = b1[h];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) acc[h] += t[h];
        }
        for (int h = 0; h < H; h++) if (acc[h] < 0.0f) acc[h] = 0.0f;
        for (int c = 0; c < C; c++) sc[c] = b2[c];
        for (int h = 0; h < H; h++) {
            float ah = acc[h];
            if (ah == 0.0f) continue;
            for (int c = 0; c < C; c++) sc[c] += ah * W2[(long)h * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```