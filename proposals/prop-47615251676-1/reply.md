```hypothesis
Family: label-rnn (Simple Recurrent Network with tanh activation, hidden size 64).
Why: Character-level language modeling benefits from sequential processing; an RNN captures variable-length dependencies within the fixed 16-byte context better than fixed-window feedforward or n-gram models. The small hidden size keeps inference fast (≈65k multiply-adds/item) while providing enough capacity to beat Kneser-Ney (dev 0.5157).
Failure: Dev accuracy ≤ 0.5157 or instructions per item > 2× label-kn (if label-kn cost were known).
```

```python
"""label-rnn: Simple Recurrent Network for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Architecture: 16-step unrolled RNN, embedding 256xH, tanh hidden H=64, output H->C=65.
Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights format: magic 0x524E4E31, int32 d=16 H C; float32 emb[256*H], Whh[H*H], bh[H], Who[H*C], bo[C]."""
import json, math, struct, sys

import numpy as np

H = 64
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_cross_entropy_grad(logits, y):
    """Return dlogits = softmax(logits) - one_hot(y), shape (B, C)."""
    B, C = logits.shape
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits, dtype=np.float32)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]  # 16
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Parameters (float32)
    emb = (rng.uniform(-1, 1, (256, H)) * math.sqrt(6.0 / 256)).astype(np.float32)
    Whh = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / H)).astype(np.float32)
    bh = np.zeros(H, np.float32)
    Who = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    bo = np.zeros(C, np.float32)

    params = [emb, Whh, bh, Who, bo]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    idx = np.arange(n)

    for _ in range(max_epochs):
        rng.shuffle(idx)
        for s in range(0, n, BATCH):
            batch_idx = idx[s:s + BATCH]
            xb = X[batch_idx]          # (B, 16)
            yb = y[batch_idx]          # (B,)
            B = xb.shape[0]

            # Forward pass
            h = np.zeros((B, H), np.float32)
            hs = [h]  # store h_0..h_16
            for step in range(d):
                # emb[xb[:, step]] -> (B, H)
                h = np.tanh(emb[xb[:, step]] + h @ Whh.T + bh, dtype=np.float32)
                hs.append(h)
            logits = hs[-1] @ Who.T + bo  # (B, C)

            # Loss gradient
            dlogits = softmax_cross_entropy_grad(logits, yb)  # (B, C)

            # Gradients
            g_Who = dlogits.T @ hs[-1]                     # (C, H) -> transpose later
            g_bo = dlogits.sum(axis=0)
            g_emb = np.zeros_like(emb)
            g_Whh = np.zeros_like(Whh)
            g_bh = np.zeros_like(bh)

            dh_next = dlogits @ Who  # (B, H)
            for step in reversed(range(d)):
                h_t = hs[step + 1]
                h_prev = hs[step]
                da = dh_next * (1.0 - h_t * h_t)  # (B, H)
                # emb gradient
                np.add.at(g_emb, xb[:, step], da)
                # Whh gradient
                g_Whh += da.T @ h_prev
                # bh gradient
                g_bh += da.sum(axis=0)
                # propagate to previous step
                dh_next = da @ Whh

            grads = [g_emb, g_Whh, g_bh, g_Who.T, g_bo]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] *= 0.9; m[i] += 0.1 * gr
                v[i] *= 0.999; v[i] += 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * (m_hat / (np.sqrt(v_hat) + 1e-8) + L2 * p)

    # Pack weights
    magic = 0x524E4E31  # 'RNN1'
    header = struct.pack("<4i", magic, d, H, C)
    body = (emb.astype("<f4").tobytes() +
            Whh.astype("<f4").tobytes() +
            bh.astype("<f4").tobytes() +
            Who.astype("<f4").tobytes() +
            bo.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index). */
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
    if (nw < 16 || hd[0] != 0x524E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 16 || H <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected_floats = 256L * H + (long)H * H + H + (long)H * C + C;
    if (nw != 16 + 4 * expected_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *Whh = emb + 256L * H;
    const float *bh = Whh + (long)H * H;
    const float *Who = bh + H;
    const float *bo = Who + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = (float *)calloc(H, sizeof(float));
    float *a = (float *)malloc(H * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memset(h, 0, H * sizeof(float));
        for (int step = 0; step < d; step++) {
            const float *e = emb + (long)xi[step] * H;
            /* a = e + Whh * h + bh */
            for (int j = 0; j < H; j++) {
                float sum = e[j] + bh[j];
                const float *w = Whh + (long)j * H;
                for (int k = 0; k < H; k++) sum += w[k] * h[k];
                a[j] = tanhf(sum);
            }
            memcpy(h, a, H * sizeof(float));
        }
        /* logits = Who * h + bo */
        for (int c = 0; c < C; c++) {
            float sum = bo[c];
            const float *w = Who + (long)c * H;
            for (int j = 0; j < H; j++) sum += w[j] * h[j];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        out_byte = best;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```