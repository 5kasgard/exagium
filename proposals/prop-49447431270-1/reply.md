```hypothesis
A small Elman RNN with byte embeddings processes the 16-byte context sequentially, capturing longer-range dependencies than bag-of-words MLPs or fixed-order n-grams. With 32-dim embeddings and 64 hidden units it has ~30k parameters, trainable in minutes on 24k sequences. If dev accuracy stays ≤0.5157, the task is either too data-limited for recurrence to help or the 16-byte window is too short for RNNs to outperform strong n-gram smoothing.
```

```python
import json, math, struct, sys

import numpy as np

# hyper-parameters
E = 32          # embedding dim
H = 64          # hidden dim
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 20

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy_grad(logits, targets):
    # logits: (B, C), targets: (B,)
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), targets] -= 1.0
    return (probs / B).astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # parameters
    emb = (rng.normal(0, 0.1, (256, E))).astype(np.float32)
    Wxh = (rng.normal(0, math.sqrt(2.0 / (E + H)), (E, H))).astype(np.float32)
    Whh = (rng.normal(0, math.sqrt(2.0 / (H + H)), (H, H))).astype(np.float32)
    bh  = np.zeros(H, np.float32)
    Why = (rng.normal(0, math.sqrt(2.0 / (H + C)), (H, C))).astype(np.float32)
    by  = np.zeros(C, np.float32)

    params = [emb, Wxh, Whh, bh, Why, by]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_bytes[idx]          # (B, d)
            yb = y[idx]                # (B,)
            B = xb.shape[0]

            # forward
            h = np.zeros((B, H), np.float32)
            hs = [h]
            for step in range(d):
                x_emb = emb[xb[:, step]]          # (B, E)
                h = np.tanh(x_emb @ Wxh + h @ Whh + bh)
                hs.append(h)
            logits = h @ Why + by                  # (B, C)

            # loss gradient
            g_logits = softmax_cross_entropy_grad(logits, yb)   # (B, C)

            # backward
            g_Why = hs[-1].T @ g_logits + L2 * Why
            g_by  = g_logits.sum(0)
            g_h = g_logits @ Why.T                     # (B, H)

            g_Wxh = np.zeros_like(Wxh)
            g_Whh = np.zeros_like(Whh)
            g_bh  = np.zeros_like(bh)
            g_emb = np.zeros_like(emb)

            for step in reversed(range(d)):
                h_prev = hs[step]
                h_cur  = hs[step + 1]
                # tanh derivative
                g_pre = g_h * (1 - h_cur * h_cur)      # (B, H)
                g_bh += g_pre.sum(0)
                g_Wxh += emb[xb[:, step]].T @ g_pre
                g_Whh += h_prev.T @ g_pre
                # propagate to previous step and embedding
                g_h = g_pre @ Whh.T
                # embedding gradient
                np.add.at(g_emb, xb[:, step], g_pre @ Wxh.T)

            g_Wxh += L2 * Wxh
            g_Whh += L2 * Whh
            g_Why += L2 * Why

            grads = [g_emb, g_Wxh, g_Whh, g_bh, g_Why, g_by]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, E, H, C, then arrays in order
    magic = 0x524E4E01  # "RNN1"
    out = struct.pack("<5i", magic, d, E, H, C)
    for p in params:
        out += p.astype("<f4").tobytes()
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
    if (nw < 20 || hd[0] != 0x524E4E01) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad weights dims\n"); return 3; }

    size_t expected = 20 +
        256L * E * 4 +
        E * H * 4 +
        H * H * 4 +
        H * 4 +
        H * C * 4 +
        C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *emb = p; p += 256 * E;
    const float *Wxh = p; p += E * H;
    const float *Whh = p; p += H * H;
    const float *bh  = p; p += H;
    const float *Why = p; p += H * C;
    const float *by  = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *h = calloc(H, sizeof(float));
    float *h_new = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *x_emb = malloc(E * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = emb + xi[step] * E;
            // x_emb = e
            // h_new = tanh(x_emb @ Wxh + h @ Whh + bh)
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k2 = 0; k2 < E; k2++) sum += e[k2] * Wxh[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * Whh[k2 * H + j];
                h_new[j] = tanhf(sum);
            }
            memcpy(h, h_new, H * sizeof(float));
        }
        // logits = h @ Why + by
        for (int c = 0; c < C; c++) {
            float sum = by[c];
            for (int j = 0; j < H; j++) sum += h[j] * Why[j * C + c];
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