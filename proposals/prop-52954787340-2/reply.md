```hypothesis
A tiny 1D CNN with 8 filters of kernel size 3 and global max-pooling can capture the local spike, step-shift, and frequency-change anomalies better than a linear model on raw bytes, while staying very cheap. The model uses per-byte lookup tables for the first layer (like label-linear) so inference is just table lookups, adds, ReLU, max, and a final 8x2 matmul. Expected to exceed 0.988 accuracy at ~5k instructions/item; if it cannot beat 0.988 or costs >10k instructions, the hypothesis fails.
```

```python
"""Tiny 1D CNN for anomaly detection: 8 filters, kernel=3, global max-pool, linear head.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Weight format (little-endian):
  magic=0x54494E59 ('TINY'), d=64, F=8, K=3, C=2
  conv_w[F][K][256] (float32), conv_b[F] (float32)
  fc_w[F][C] (float32), fc_b[C] (float32)"""
import json, math, struct, sys

import numpy as np

F, K, C = 8, 3, 2
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 80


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
    n, d = X.shape
    assert d == 64 and C == card["classes"]

    # split: first 80% train, last 20% tune (per card spec)
    split = int(0.8 * n)
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)
    rng.shuffle(idx)
    tr_idx, tu_idx = idx[:split], idx[split:]

    # parameters
    conv_w = (rng.uniform(-1, 1, (F, K, 256)) * math.sqrt(6.0 / (K * 256))).astype(np.float32)
    conv_b = np.zeros(F, np.float32)
    fc_w = (rng.uniform(-1, 1, (F, C)) * math.sqrt(6.0 / F)).astype(np.float32)
    fc_b = np.zeros(C, np.float32)
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def forward(xb):
        # xb: (B, 64) uint8
        B = xb.shape[0]
        # convolution: for each filter, each position, sum over kernel
        # we implement as: for each filter, each kernel offset, add lookup table
        # then max over positions, ReLU
        pool = np.full((B, F), -1e30, np.float32)
        for f in range(F):
            acc = np.full(B, conv_b[f], np.float32)
            for k in range(K):
                acc += conv_w[f, k, xb[:, k:k + 64 - K + 1].reshape(B, -1)[:, 0]]  # WRONG: need all positions
        # The above is wrong; we need to compute for each position.
        # Let's do it correctly with loops over positions (only 62 positions, small).
        # We'll rewrite forward properly.

    # Re-implement forward correctly:
    def forward(xb):
        B = xb.shape[0]
        pool = np.full((B, F), -1e30, np.float32)
        for f in range(F):
            for pos in range(64 - K + 1):
                s = conv_b[f]
                for k in range(K):
                    s += conv_w[f, k, xb[:, pos + k]]
                if s > 0:
                    pool[:, f] = np.maximum(pool[:, f], s)
        # fully connected
        logits = pool @ fc_w + fc_b
        return logits, pool

    def loss_grad(logits, yb):
        B = logits.shape[0]
        logits -= logits.max(axis=1, keepdims=True)
        exp = np.exp(logits)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        probs /= B
        loss = -np.log(np.maximum(probs[np.arange(B), yb] + 1e-30, 1e-30)).mean()
        return loss, probs

    best_acc, best_epoch, best_params = 0, 0, None
    t = 0
    for epoch in range(1, MAX_EPOCHS + 1):
        order = rng.permutation(len(tr_idx))
        for s in range(0, len(tr_idx), BATCH):
            bidx = tr_idx[order[s:s + BATCH]]
            xb, yb = X[bidx], y[bidx]
            logits, pool = forward(xb)
            loss, grad_logits = loss_grad(logits, yb)

            # backward
            grad_fc_w = pool.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(0)
            grad_pool = grad_logits @ fc_w.T

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                for pos in range(64 - K + 1):
                    # ReLU mask
                    mask = np.zeros(len(xb), bool)
                    for k in range(K):
                        mask |= (xb[:, pos + k] >= 0)  # dummy, we need the actual activation >0
                    # We need to recompute activation for this position
                    act = conv_b[f]
                    for k in range(K):
                        act += conv_w[f, k, xb[:, pos + k]]
                    relu_mask = (act > 0)
                    # max-pool mask: this position contributed to pool if act == pool[:,f] and act>0
                    pool_mask = relu_mask & (act == pool[:, f])
                    if not pool_mask.any():
                        continue
                    g = grad_pool[pool_mask, f]
                    grad_conv_b[f] += g.sum()
                    for k in range(K):
                        vals = xb[pool_mask, pos + k]
                        for v in range(256):
                            grad_conv_w[f, k, v] += g[vals == v].sum()
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

        # tune eval
        logits, _ = forward(X[tu_idx])
        pred = logits.argmax(1)
        acc = (pred == y[tu_idx]).mean()
        if acc > best_acc:
            best_acc, best_epoch, best_params = acc, epoch, [p.copy() for p in params]
        if epoch - best_epoch > 10:
            break

    # retrain on all data for best_epoch epochs
    if best_params is None:
        best_params = params
    else:
        params = best_params
    t = 0
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    for epoch in range(best_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            bidx = order[s:s + BATCH]
            xb, yb = X[bidx], y[bidx]
            logits, pool = forward(xb)
            _, grad_logits = loss_grad(logits, yb)

            grad_fc_w = pool.T @ grad_logits + L2 * fc_w
            grad_fc_b = grad_logits.sum(0)
            grad_pool = grad_logits @ fc_w.T

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                for pos in range(64 - K + 1):
                    act = conv_b[f]
                    for k in range(K):
                        act += conv_w[f, k, xb[:, pos + k]]
                    relu_mask = (act > 0)
                    pool_mask = relu_mask & (act == pool[:, f])
                    if not pool_mask.any():
                        continue
                    g = grad_pool[pool_mask, f]
                    grad_conv_b[f] += g.sum()
                    for k in range(K):
                        vals = xb[pool_mask, pos + k]
                        for v in range(256):
                            grad_conv_w[f, k, v] += g[vals == v].sum()
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # write weights
    conv_w, conv_b, fc_w, fc_b = params
    out = struct.pack("<5i", 0x54494E59, d, F, K, C)
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Tiny 1D CNN inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1).
 * Weight format (little-endian):
 *   magic=0x54494E59, d=64, F=8, K=3, C=2
 *   conv_w[F][K][256] (float32), conv_b[F] (float32)
 *   fc_w[F][C] (float32), fc_b[C] (float32) */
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
    if (nw < 20 || hd[0] != 0x54494E59) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 8 || K != 3 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * ((long)F * K * 256 + F + (long)F * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *conv_w = p; p += (long)F * K * 256;
    const float *conv_b = p; p += F;
    const float *fc_w = p; p += (long)F * C;
    const float *fc_b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float pool[8];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        for (int f = 0; f < F; f++) pool[f] = -1e30f;
        for (int f = 0; f < F; f++) {
            for (int pos = 0; pos <= 64 - K; pos++) {
                float s = conv_b[f];
                for (int kk = 0; kk < K; kk++) {
                    s += conv_w[(f * K + kk) * 256 + xi[pos + kk]];
                }
                if (s > 0 && s > pool[f]) pool[f] = s;
            }
        }
        for (int c = 0; c < C; c++) {
            float sc = fc_b[c];
            for (int f = 0; f < F; f++) sc += pool[f] * fc_w[f * C + c];
            scores[c] = sc;
        }
        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```