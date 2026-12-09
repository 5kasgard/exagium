```hypothesis
A small fixed-context RNN with shared character embeddings captures sequential dependencies better than n-grams.
The 16-byte context is processed step-by-step with a 64-unit tanh RNN, trained with Adam on the full 24k sequences.
If dev accuracy does not exceed 0.52 (beating Kneser-Ney's 0.5157), the model lacks sufficient capacity or training.
```

```python
"""RNN family for next-character prediction: 16-byte context -> 65 classes.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: embedding(256,32) -> RNN(64, tanh) x16 -> linear(65). Adam lr=1e-3, L2=1e-5, batch=64, epochs=50.
Weights format: magic 0x524E4E01, int32 d,D,H,C,V; float32 emb[V*D], Wxh[D*H], Whh[H*H], bh[H], Why[H*C], by[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
D, H = 32, 64
LR, L2, BATCH, EPOCHS = 1e-3, 1e-5, 64, 50
VOCAB = 256  # input byte values


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    assert d == 16 and C == 65

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]

    rng = np.random.default_rng(SEED)

    # Xavier initialization
    scale_emb = math.sqrt(6.0 / (VOCAB + D))
    emb = rng.uniform(-scale_emb, scale_emb, (VOCAB, D)).astype(np.float32)

    scale_xh = math.sqrt(6.0 / (D + H))
    Wxh = rng.uniform(-scale_xh, scale_xh, (D, H)).astype(np.float32)

    scale_hh = math.sqrt(6.0 / (H + H))
    Whh = rng.uniform(-scale_hh, scale_hh, (H, H)).astype(np.float32)

    bh = np.zeros(H, np.float32)

    scale_hy = math.sqrt(6.0 / (H + C))
    Why = rng.uniform(-scale_hy, scale_hy, (H, C)).astype(np.float32)
    by = np.zeros(C, np.float32)

    params = [emb, Wxh, Whh, bh, Why, by]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X_bytes[idx]          # (b, 16) uint8
            yb = y[idx]                # (b,)
            b = xb.shape[0]

            # Forward
            x_emb = emb[xb]            # (b, 16, D)
            h = np.zeros((b, H), np.float32)
            a_list = []
            h_list = []
            for step in range(16):
                a = x_emb[:, step] @ Wxh + h @ Whh + bh
                h = np.tanh(a)
                a_list.append(a)
                h_list.append(h)

            logits = h @ Why + by                     # (b, C)
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # Loss gradient
            dlogits = probs
            dlogits[np.arange(b), yb] -= 1.0
            dlogits /= b

            # Output layer grads
            dWhy = h.T @ dlogits
            dby = dlogits.sum(axis=0)
            dh = dlogits @ Why.T                      # (b, H)

            # Backprop through time
            dWxh = np.zeros((D, H), np.float32)
            dWhh = np.zeros((H, H), np.float32)
            dbh = np.zeros(H, np.float32)
            dh_next = np.zeros((b, H), np.float32)

            for step in reversed(range(16)):
                dh_total = dh + dh_next
                da = dh_total * (1.0 - h_list[step] ** 2)   # (b, H)
                dWxh += x_emb[:, step].T @ da
                if step > 0:
                    dWhh += h_list[step - 1].T @ da
                else:
                    # h_{-1} is zero, no contribution
                    pass
                dbh += da.sum(axis=0)
                dh_next = da @ Whh.T

            # Embedding gradients
            demb = np.zeros((VOCAB, D), np.float32)
            for step in range(16):
                da = (dh + dh_next) * (1.0 - h_list[step] ** 2)  # recompute? better to store da per step
                # Actually we need da for each step. We'll recompute in a separate loop for clarity.
                pass
            # Instead, we can accumulate embedding grads during the backward loop above.
            # Let's restructure: store da for each step.
            # We'll redo the backward loop with da storage.

            # Recompute backward with da storage (simpler and fast enough for small sizes)
            da_list = []
            dh_next = np.zeros((b, H), np.float32)
            for step in reversed(range(16)):
                dh_total = dh + dh_next
                da = dh_total * (1.0 - h_list[step] ** 2)
                da_list.append(da)
                dh_next = da @ Whh.T
            da_list.reverse()  # now in forward order

            dWxh = np.zeros((D, H), np.float32)
            dWhh = np.zeros((H, H), np.float32)
            dbh = np.zeros(H, np.float32)
            demb = np.zeros((VOCAB, D), np.float32)

            for step in range(16):
                da = da_list[step]
                dWxh += x_emb[:, step].T @ da
                if step > 0:
                    dWhh += h_list[step - 1].T @ da
                dbh += da.sum(axis=0)
                # embedding gradient: scatter-add
                np.add.at(demb, xb[:, step], da @ Wxh.T)

            # L2 regularization gradients (only on weight matrices)
            dWxh += 2 * L2 * Wxh
            dWhh += 2 * L2 * Whh
            dWhy += 2 * L2 * Why
            demb += 2 * L2 * emb

            grads = [demb, dWxh, dWhh, dbh, dWhy, dby]

            t += 1
            for i, (p, g) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * g
                v[i] = 0.999 * v[i] + 0.001 * g * g
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    emb, Wxh, Whh, bh, Why, by = params
    magic = 0x524E4E01
    header = struct.pack("<6i", magic, d, D, H, C, VOCAB)
    body = (emb.astype("<f4").tobytes() +
            Wxh.astype("<f4").tobytes() +
            Whh.astype("<f4").tobytes() +
            bh.astype("<f4").tobytes() +
            Why.astype("<f4").tobytes() +
            by.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* RNN inference for next-character prediction: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index 0..64). */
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
    if (nw < 24 || hd[0] != 0x524E4E01) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4], V = hd[5];
    if (d != 16 || C != 65 || V != 256 || D != 32 || H != 64) {
        fprintf(stderr, "unexpected dimensions\n"); return 3;
    }
    long expected = 24 + 4L * ((long)V * D + (long)D * H + (long)H * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *Wxh = emb + (long)V * D;
    const float *Whh = Wxh + (long)D * H;
    const float *bh  = Whh + (long)H * H;
    const float *Why = bh + H;
    const float *by  = Why + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *a = malloc(H * sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *x_emb = malloc(D * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = emb + xi[step] * D;
            /* a = x_emb @ Wxh + h @ Whh + bh */
            for (int j = 0; j < H; j++) {
                float sum = bh[j];
                for (int k2 = 0; k2 < D; k2++) sum += e[k2] * Wxh[k2 * H + j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * Whh[k2 * H + j];
                a[j] = tanhf(sum);
            }
            memcpy(h, a, H * sizeof(float));
        }
        /* logits = h @ Why + by */
        for (int c = 0; c < C; c++) {
            float sum = by[c];
            for (int j = 0; j < H; j++) sum += h[j] * Why[j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```