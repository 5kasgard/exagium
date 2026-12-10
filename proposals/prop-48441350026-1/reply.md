```hypothesis
A small Elman RNN with shared byte embeddings should capture sequential dependencies better than n-grams or fixed-context linear models. The 16-byte context is short enough for a recurrent network to model effectively, and the parameter count (~18k) fits easily in CPU cache for fast inference. If dev accuracy does not exceed 0.5157 (label-kn), the recurrence adds no value over smoothed n-grams for this context length.
```

```python
"""Elman RNN with shared byte embeddings for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format: magic 0x524E4E01, E, H, C, ctx; float32 arrays in order:
emb[256*E], W_xh[E*H], W_hh[H*H], b_h[H], W_hy[H*C], b_y[C]."""
import json, math, struct, sys

import numpy as np

E, H = 32, 64
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100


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
    ctx = card["input"]["bytes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.normal(0, 0.01, (256, E))).astype(np.float32)
    W_xh = (rng.normal(0, math.sqrt(2.0 / (E + H)), (E, H))).astype(np.float32)
    W_hh = (rng.normal(0, math.sqrt(2.0 / (H + H)), (H, H))).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    W_hy = (rng.normal(0, math.sqrt(2.0 / (H + C)), (H, C))).astype(np.float32)
    b_y = np.zeros(C, np.float32)
    params = [emb, W_xh, W_hh, b_h, W_hy, b_y]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, ctx)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # forward
            h = np.zeros((B, H), np.float32)
            hs = [h.copy()]
            for step in range(ctx):
                x_emb = emb[xb[:, step]]                 # (B, E)
                a = x_emb @ W_xh + h @ W_hh + b_h        # (B, H)
                h = np.tanh(a, dtype=np.float32)
                hs.append(h.copy())
            logits = h @ W_hy + b_y                      # (B, C)

            # softmax + cross-entropy gradient
            max_logits = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logits, dtype=np.float32)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            probs /= B                                    # dlogits (B, C)

            # output layer gradients
            g_W_hy = hs[-1].T @ probs + L2 * W_hy
            g_b_y = probs.sum(axis=0)
            dh = probs @ W_hy.T                           # (B, H)

            # backprop through time
            g_W_xh = np.zeros_like(W_xh)
            g_W_hh = np.zeros_like(W_hh)
            g_b_h = np.zeros_like(b_h)
            g_emb = np.zeros_like(emb)
            dh_next = np.zeros((B, H), np.float32)
            for step in reversed(range(ctx)):
                dh_total = dh + dh_next
                h_t = hs[step + 1]
                dtanh = (1.0 - h_t * h_t) * dh_total     # (B, H)
                g_b_h += dtanh.sum(axis=0)
                x_emb = emb[xb[:, step]]
                g_W_xh += x_emb.T @ dtanh
                if step > 0:
                    g_W_hh += hs[step].T @ dtanh
                    dh_next = dtanh @ W_hh.T
                else:
                    dh_next.fill(0.0)
                # embedding gradients
                for b in range(B):
                    g_emb[xb[b, step]] += dtanh[b] @ W_xh.T

            grads = [g_emb, g_W_xh, g_W_hh, g_b_h, g_W_hy, g_b_y]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1.0 - 0.9 ** t)
                v_hat = v / (1.0 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x524E4E01  # 'RNN\x01'
    header = struct.pack("<5i", magic, E, H, C, ctx)
    arrays = [emb, W_xh, W_hh, b_h, W_hy, b_y]
    body = b"".join(arr.astype("<f4").tobytes() for arr in arrays)
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Elman RNN inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte (class index 0..64). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x524E4E01) { fprintf(stderr, "bad magic\n"); return 3; }
    int E = hd[1], H = hd[2], C = hd[3], ctx = hd[4];
    if (ctx != 16 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }

    size_t expected = 20 +
        (size_t)256 * E * 4 +
        (size_t)E * H * 4 +
        (size_t)H * H * 4 +
        (size_t)H * 4 +
        (size_t)H * C * 4 +
        (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(wb + 20);
    const float *emb = p; p += 256 * E;
    const float *W_xh = p; p += E * H;
    const float *W_hh = p; p += H * H;
    const float *b_h = p; p += H;
    const float *W_hy = p; p += H * C;
    const float *b_y = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *x_emb = malloc(E * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)ctx) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, ctx); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < ctx; step++) {
            const float *e = emb + xi[step] * E;
            memcpy(x_emb, e, E * sizeof(float));

            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k = 0; k < E; k++) sum += x_emb[k] * W_xh[k * H + j];
                for (int k = 0; k < H; k++) sum += h[k] * W_hh[k * H + j];
                h_new[j] = tanhf(sum);
            }
            memcpy(h, h_new, H * sizeof(float));
        }

        for (int c = 0; c < C; c++) {
            float s = b_y[c];
            for (int j = 0; j < H; j++) s += h[j] * W_hy[j * C + c];
            scores[c] = s;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```