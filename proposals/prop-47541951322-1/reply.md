```hypothesis
A simple recurrent neural network (RNN) with shared byte embeddings processes the 16-byte context sequentially, capturing positional and sequential dependencies that n-gram models miss. With a small hidden layer (64 units) and embedding size (32), it stays fast and tiny. If dev accuracy does not exceed 0.52, the hypothesis fails.
```

```python
"""Simple RNN with shared embeddings for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weight format (little-endian):
  magic 0x524E4E01, d=16, E=32, H=64, C=65
  embed[256][E], W_xh[E][H], W_hh[H][H], b_h[H], W_hy[H][C], b_y[C] (all float32)"""
import json, math, struct, sys

import numpy as np

SEED = 1
E, H = 32, 64
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1e-3, 1e-5, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def rnn_forward(x, params, cache=False):
    """x: (B, d) uint8 indices. Returns logits (B, C) and optionally cache."""
    embed, W_xh, W_hh, b_h, W_hy, b_y = params
    B, d = x.shape
    h = np.zeros((B, H), np.float32)
    xs = []  # store embedded x for backward
    hs = [h.copy()]  # h_0 .. h_d
    for t in range(d):
        e = embed[x[:, t]]          # (B, E)
        xs.append(e)
        h = np.tanh(e @ W_xh + h @ W_hh + b_h)
        hs.append(h.copy())
    logits = h @ W_hy + b_y
    if cache:
        return logits, (xs, hs)
    return logits


def softmax_cross_entropy_grad(logits, y):
    """Return dlogits (B, C) for cross-entropy."""
    B = logits.shape[0]
    probs = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs /= probs.sum(axis=1, keepdims=True)
    probs[np.arange(B), y] -= 1.0
    return probs / B


def rnn_backward(dlogits, y, params, cache):
    embed, W_xh, W_hh, b_h, W_hy, b_y = params
    xs, hs = cache
    B, d = xs[0].shape[0], len(xs)
    # output layer grads
    dW_hy = hs[-1].T @ dlogits
    db_y = dlogits.sum(axis=0)
    dh = dlogits @ W_hy.T  # (B, H)
    # recurrent grads
    dW_xh = np.zeros_like(W_xh)
    dW_hh = np.zeros_like(W_hh)
    db_h = np.zeros_like(b_h)
    dembed = np.zeros_like(embed)
    for t in reversed(range(d)):
        dtanh = dh * (1 - hs[t + 1] ** 2)  # (B, H)
        dW_xh += xs[t].T @ dtanh
        dW_hh += hs[t].T @ dtanh
        db_h += dtanh.sum(axis=0)
        dembed[x[:, t]] += dtanh @ W_xh.T
        dh = dtanh @ W_hh.T
    # L2 regularization
    for p, dp in zip(params, [dembed, dW_xh, dW_hh, db_h, dW_hy, db_y]):
        dp += L2 * p
    return [dembed, dW_xh, dW_hh, db_h, dW_hy, db_y]


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Xavier init
    embed = (rng.uniform(-1, 1, (256, E)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W_xh = (rng.uniform(-1, 1, (E, H)) * math.sqrt(6.0 / E)).astype(np.float32)
    W_hh = (rng.uniform(-1, 1, (H, H)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    W_hy = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b_y = np.zeros(C, np.float32)
    params = [embed, W_xh, W_hh, b_h, W_hy, b_y]

    # Adam state
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            logits, cache = rnn_forward(xb, params, cache=True)
            dlogits = softmax_cross_entropy_grad(logits, yb)
            grads = rnn_backward(dlogits, yb, params, cache)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<5i", 0x524E4E01, d, E, H, C)
    for p in params:
        out += p.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Simple RNN inference: ./infer weights.bin in.rec N
 * Each input record is 16 bytes; output is one byte (class index). */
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
    if (d != 16 || C < 1 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * ((long)256 * E + (long)E * H + (long)H * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *embed = (const float *)(hd + 5);
    const float *W_xh = embed + 256L * E;
    const float *W_hh = W_xh + (long)E * H;
    const float *b_h = W_hh + (long)H * H;
    const float *W_hy = b_h + H;
    const float *b_y = W_hy + (long)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = calloc(H, sizeof(float));
    float *logits = malloc(C * sizeof(float));
    float *tmp = malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h, 0, H * sizeof(float));
        for (int t = 0; t < d; t++) {
            const float *e = embed + xi[t] * E;
            for (int j = 0; j < H; j++) {
                float sum = b_h[j];
                for (int k = 0; k < E; k++) sum += e[k] * W_xh[k * H + j];
                for (int k = 0; k < H; k++) sum += h[k] * W_hh[k * H + j];
                tmp[j] = tanhf(sum);
            }
            memcpy(h, tmp, H * sizeof(float));
        }
        for (int c = 0; c < C; c++) {
            float sum = b_y[c];
            for (int j = 0; j < H; j++) sum += h[j] * W_hy[j * C + c];
            logits[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```