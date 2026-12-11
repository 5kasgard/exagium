```hypothesis
A small Elman RNN with byte embeddings processes the 16-byte context sequentially, capturing longer-range dependencies than fixed-window n-grams or MLPs. With 64-d embeddings and 128 hidden units it has ~49k parameters, trains in seconds on CPU, and should surpass the 0.5157 dev accuracy of interpolated Kneser-Ney. If dev accuracy stays ≤0.5157, the hypothesis fails.
```

```python
"""Elman RNN with byte embeddings for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: int32 magic 0x524E4E4C, E, H, C, d; float32 arrays in order:
emb[256*E], Wxh[H*E], Whh[H*H], bh[H], Why[C*H], by[C]."""
import json, math, struct, sys

import numpy as np

E, H = 64, 128          # embedding dim, hidden size
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-5, 64, 600000, 30
CLIP = 5.0              # gradient clip

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def softmax_cross_entropy(logits, y):
    """logits (B,C), y (B,) -> loss, dlogits (B,C)"""
    B = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    sums = exp.sum(axis=1, keepdims=True)
    probs = exp / sums
    loss = -np.log(probs[np.arange(B), y] + 1e-12).mean()
    dlogits = probs
    dlogits[np.arange(B), y] -= 1.0
    dlogits /= B
    return loss, dlogits.astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]       # 16
    rng = np.random.default_rng(SEED)

    # Xavier init
    emb = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / (256 + E))).astype(np.float32)
    Wxh = (rng.uniform(-1, 1, (H, E)) * math.sqrt(6.0 / (E + H))).astype(np.float32)
    Whh = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / (H + H))).astype(np.float32)
    bh  = np.zeros(H, np.float32)
    Why = (rng.uniform(-1, 1, (C, H)) * math.sqrt(6.0 / (H + C))).astype(np.float32)
    by  = np.zeros(C, np.float32)

    params = [emb, Wxh, Whh, bh, Why, by]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]  # m, v for Adam
    t = 0
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # forward
            h = np.zeros((B, H), np.float32)
            hs = np.zeros((B, d, H), np.float32)  # store for backprop
            for step in range(d):
                x_emb = emb[xb[:, step]]          # (B, E)
                h = np.tanh(x_emb @ Wxh.T + h @ Whh.T + bh, dtype=np.float32)
                hs[:, step] = h
            logits = h @ Why.T + by               # (B, C)

            loss, dlogits = softmax_cross_entropy(logits, yb)

            # backward
            dWhy = dlogits.T @ h
            dby  = dlogits.sum(axis=0)

            dh_next = dlogits @ Why               # (B, H)
            dWxh = np.zeros_like(Wxh)
            dWhh = np.zeros_like(Whh)
            dbh  = np.zeros_like(bh)
            demb = np.zeros_like(emb)

            for step in reversed(range(d)):
                h_t = hs[:, step]
                dtanh = dh_next * (1.0 - h_t * h_t)   # (B, H)
                x_emb = emb[xb[:, step]]
                dWxh += dtanh.T @ x_emb
                dbh  += dtanh.sum(axis=0)
                if step > 0:
                    dWhh += dtanh.T @ hs[:, step - 1]
                    dh_next = dtanh @ Whh
                else:
                    dh_next = dtanh @ Whh  # not used further
                # embedding gradient
                np.add.at(demb, xb[:, step], dtanh @ Wxh)

            grads = [demb, dWxh, dWhh, dbh, dWhy, dby]

            # L2
            for p, g in zip(params, grads):
                g += L2 * p

            # clip
            norm = math.sqrt(sum((g * g).sum() for g in grads))
            if norm > CLIP:
                scale = CLIP / norm
                for g in grads:
                    g *= scale

            # Adam update
            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * g
                v *= 0.999; v += 0.001 * g * g
                m_hat = m / (1.0 - 0.9 ** t)
                v_hat = v / (1.0 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x524E4E4C  # 'RNNC'
    header = struct.pack("<5i", magic, E, H, C, d)
    arrays = [emb, Wxh, Whh, bh, Why, by]
    body = b"".join(arr.astype("<f4").tobytes() for arr in arrays)
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* Elman RNN inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte class index. */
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
    if (nw < 20 || hd[0] != 0x524E4E4C) { fprintf(stderr, "bad weights\n"); return 3; }
    int E = hd[1], H = hd[2], C = hd[3], d = hd[4];
    if (C < 1 || C > 256 || d != 16) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * ((long)256 * E + (long)H * E + (long)H * H + H + (long)C * H + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 5);
    const float *Wxh = emb + 256 * E;
    const float *Whh = Wxh + (long)H * E;
    const float *bh  = Whh + (long)H * H;
    const float *Why = bh  + H;
    const float *by  = Why + (long)C * H;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *x_emb = malloc(E * sizeof(float));
    float *dh = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = emb + xi[step] * E;
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                const float *wxh = Wxh + j * E;
                const float *whh = Whh + j * H;
                for (int k2 = 0; k2 < E; k2++) sum += e[k2] * wxh[k2];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * whh[k2];
                h[j] = tanhf(sum);
            }
        }
        for (int c = 0; c < C; c++) {
            float sum = by[c];
            const float *why = Why + c * H;
            for (int j = 0; j < H; j++) sum += h[j] * why[j];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```