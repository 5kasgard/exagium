```hypothesis
We propose label-rnn: a tiny Elman RNN (64 hidden units, tanh) that processes the 16-byte context sequentially.
RNNs naturally model variable-length dependencies and sequential character patterns, which fixed-window models (linear, MLP) and n-gram backoff (Kneser-Ney) handle differently.
With only 24k training sequences, the low parameter count (~25k) and sequential inductive bias should generalize well.
If dev accuracy does not exceed 0.5157, it shows the data is too scarce for neural sequential models to surpass well-tuned n-gram smoothing.
```

```python
"""label-rnn: tiny Elman RNN for next-character prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format (little-endian):
  magic(0x524E4E01), d, H, C (int32 each)
  embed[256*H], W_hh[H*H], b_h[H], h0[H], W_hy[H*C], b_y[C] (float32 each)"""
import json, math, struct, sys

import numpy as np

H = 64
SEED = 1
LR = 1e-3
BATCH = 64
EPOCHS = 20
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # init
    embed = (rng.normal(0, 1/math.sqrt(H), (256, H))).astype(np.float32)
    W_hh = (rng.normal(0, 1/math.sqrt(H), (H, H))).astype(np.float32)
    b_h = np.zeros(H, np.float32)
    h0 = np.zeros(H, np.float32)
    W_hy = (rng.normal(0, 1/math.sqrt(H), (H, C))).astype(np.float32)
    b_y = np.zeros(C, np.float32)

    params = [embed, W_hh, b_h, h0, W_hy, b_y]
    shapes = [p.shape for p in params]
    m = [np.zeros(s, np.float32) for s in shapes]
    v = [np.zeros(s, np.float32) for s in shapes]
    t = 0

    def forward_batch(x_batch):
        # x_batch: (B, d) uint8
        B = x_batch.shape[0]
        h = np.tile(h0, (B, 1))
        for step in range(d):
            x = embed[x_batch[:, step]]  # (B, H)
            h = np.tanh(x + h @ W_hh + b_h)
        logits = h @ W_hy + b_y
        return logits, h

    def loss_grad(logits, y_batch):
        # logits (B, C), y_batch (B,)
        B = logits.shape[0]
        max_logits = logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits - max_logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(B), y_batch] -= 1.0
        probs /= B
        loss = -np.log(np.maximum(probs[np.arange(B), y_batch] + 1, 1e-12)).mean()
        return loss, probs

    def backward_batch(x_batch, y_batch, probs, h_final):
        # compute gradients for all params using BPTT
        B = x_batch.shape[0]
        # output layer grads
        grad_W_hy = h_final.T @ probs  # (H, C)
        grad_b_y = probs.sum(axis=0)   # (C,)
        grad_h = probs @ W_hy.T        # (B, H)

        # initialize recurrent grads
        grad_embed = np.zeros_like(embed)
        grad_W_hh = np.zeros_like(W_hh)
        grad_b_h = np.zeros_like(b_h)
        grad_h0 = np.zeros_like(h0)

        # backprop through time
        dh_next = grad_h
        h_seq = np.zeros((B, d+1, H), np.float32)
        h_seq[:, 0] = h0
        # recompute hidden states for backward pass
        h = h0
        for step in range(d):
            x = embed[x_batch[:, step]]
            h = np.tanh(x + h @ W_hh + b_h)
            h_seq[:, step+1] = h

        for step in reversed(range(d)):
            h_t = h_seq[:, step+1]
            h_prev = h_seq[:, step]
            x_t = embed[x_batch[:, step]]
            dtanh = (1 - h_t * h_t) * dh_next  # (B, H)
            # grads for this step
            grad_embed[x_batch[:, step]] += dtanh
            grad_W_hh += h_prev.T @ dtanh
            grad_b_h += dtanh.sum(axis=0)
            dh_next = dtanh @ W_hh.T

        grad_h0 = dh_next.sum(axis=0)

        return [grad_embed, grad_W_hh, grad_b_h, grad_h0, grad_W_hy, grad_b_y]

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            x_batch, y_batch = X[idx], y[idx]
            logits, h_final = forward_batch(x_batch)
            loss, probs = loss_grad(logits, y_batch)
            grads = backward_batch(x_batch, y_batch, probs, h_final)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # pack weights
    magic = 0x524E4E01
    out = struct.pack("<4i", magic, d, H, C)
    out += embed.astype("<f4").tobytes()
    out += W_hh.astype("<f4").tobytes()
    out += b_h.astype("<f4").tobytes()
    out += h0.astype("<f4").tobytes()
    out += W_hy.astype("<f4").tobytes()
    out += b_y.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-rnn inference: ./infer weights.bin in.rec N
 * Input record: 16 raw bytes. Output record: 1 byte class index (argmax). */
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
    if (nw < 16 || hd[0] != 0x524E4E01) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (d != 16 || H != 64 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16
        + 4L * (256L * H + (long)H * H + H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *embed = p; p += 256 * H;
    const float *W_hh = p; p += H * H;
    const float *b_h = p; p += H;
    const float *h0 = p; p += H;
    const float *W_hy = p; p += H * C;
    const float *b_y = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h = malloc(sizeof(float) * H);
    float *h_new = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        memcpy(h, h0, sizeof(float) * H);
        for (int step = 0; step < d; step++) {
            const float *emb = embed + xi[step] * H;
            for (int j = 0; j < H; j++) {
                float sum = emb[j] + b_h[j];
                for (int k2 = 0; k2 < H; k2++) sum += h[k2] * W_hh[k2 * H + j];
                h_new[j] = tanhf(sum);
            }
            memcpy(h, h_new, sizeof(float) * H);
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

    free(h); free(h_new); free(logits);
    return 0;
}
```