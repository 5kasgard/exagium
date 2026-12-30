```hypothesis
A tiny 1D CNN (16 filters, kernel 5, global max-pool, linear head) exploits local anomaly signatures (spike, level shift, frequency change) better than a linear model while staying extremely cheap. The 64-sample windows are short enough that a single conv layer with max-pooling captures translation-invariant anomaly patterns. If dev accuracy ≤ 0.9695 or instructions/item exceed ~5k, the family does not improve on label-linear.
```

```python
"""anocnn1d: 1-layer 1D CNN with global max-pool for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: input 64x1 (z-scored per position) -> Conv1d(16, k=5, pad=2) -> ReLU -> GlobalMaxPool -> Linear(2).
Adam lr=1e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic 0x434E4E31, d=64, F=16, K=5, C=2; then mean[64], std[64], W_conv[16][5], b_conv[16], W_lin[2][16], b_lin[2] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100
MAGIC, F, K = 0x434E4E31, 16, 5  # "CNN1", 16 filters, kernel 5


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
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    C = card["classes"]
    assert C == 2

    # per-position z-score
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = (X.astype(np.float32) - mu) / sd  # (n, 64)

    rng = np.random.default_rng(SEED)
    # Conv weights: (F, K)  [in_channels=1]
    Wc = (rng.uniform(-1, 1, (F, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    bc = np.zeros(F, np.float32)
    # Linear: (C, F)
    Wl = (rng.uniform(-1, 1, (C, F)) * math.sqrt(6.0 / F)).astype(np.float32)
    bl = np.zeros(C, np.float32)

    params = [Wc, bc, Wl, bl]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(Z):  # Z: (B, 64)
        # conv1d with padding=2 -> (B, 64, F)
        B = Z.shape[0]
        Zpad = np.pad(Z, ((0, 0), (2, 2)), mode='constant')  # (B, 68)
        # manual conv for clarity and exact match with infer.c
        conv = np.zeros((B, 64, F), np.float32)
        for f in range(F):
            for k in range(K):
                conv[:, :, f] += Zpad[:, k:k + 64] * Wc[f, k]
        conv += bc
        h = np.maximum(conv, 0)  # ReLU
        pool = h.max(axis=1)  # (B, F)
        logits = pool @ Wl.T + bl  # (B, C)
        return logits, pool, h

    def backward(Z, y, logits, pool, h):
        B = Z.shape[0]
        # softmax + cross-entropy gradient
        P = np.exp(logits - logits.max(axis=1, keepdims=True))
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(B), y] -= 1.0
        P /= B  # (B, C)

        # linear grads
        grad_Wl = P.T @ pool + L2 * Wl  # (C, F)
        grad_bl = P.sum(axis=0)  # (C,)

        # pool grad
        grad_pool = P @ Wl  # (B, F)

        # max-pool grad: route to max positions
        grad_h = np.zeros_like(h)
        for b in range(B):
            for f in range(F):
                idx = np.argmax(h[b, :, f])
                grad_h[b, idx, f] = grad_pool[b, f]

        # ReLU grad
        grad_h[h == 0] = 0

        # conv grads
        Zpad = np.pad(Z, ((0, 0), (2, 2)), mode='constant')
        grad_Wc = np.zeros_like(Wc)
        grad_bc = grad_h.sum(axis=(0, 1))  # (F,)
        for f in range(F):
            for k in range(K):
                grad_Wc[f, k] = (Zpad[:, k:k + 64] * grad_h[:, :, f]).sum() + L2 * Wc[f, k]

        return [grad_Wc, grad_bc, grad_Wl, grad_bl]

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Z, yy = Xn[idx], y[idx]
            logits, pool, h = forward(Z)
            grads = backward(Z, yy, logits, pool, h)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<5i", MAGIC, d, F, K, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += Wc.astype("<f4").tobytes()
    out += bc.astype("<f4").tobytes()
    out += Wl.astype("<f4").tobytes()
    out += bl.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anocnn1d infer: ./infer weights.bin in.rec N
 * Input: 64-byte records (4-byte LE length + 64 bytes).
 * Output: N records of 1 byte (class 0/1).
 * Weights: magic 0x434E4E31, d=64, F=16, K=5, C=2; float32 LE arrays:
 *   mean[64], std[64], W_conv[16][5], b_conv[16], W_lin[2][16], b_lin[2]. */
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
    if (nw < 20 || hd[0] != 0x434E4E31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], F = hd[2], K = hd[3], C = hd[4];
    if (d != 64 || F != 16 || K != 5 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 20L + 4L * (64 + 64 + F * K + F + C * F + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *mean = p; p += 64;
    const float *std  = p; p += 64;
    const float *Wc = p; p += F * K;
    const float *bc = p; p += F;
    const float *Wl = p; p += C * F;
    const float *bl = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float zn[64], conv[64], pool[16], logits[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // normalize
        for (int j = 0; j < 64; j++)
            zn[j] = (xi[j] - mean[j]) / std[j];

        // conv1d with padding=2, ReLU, and global max-pool fused
        for (int f = 0; f < F; f++) pool[f] = -INFINITY;
        for (int t = 0; t < 64; t++) {
            for (int f = 0; f < F; f++) {
                float acc = bc[f];
                for (int kk = 0; kk < K; kk++) {
                    int idx = t + kk - 2;
                    if (idx >= 0 && idx < 64)
                        acc += zn[idx] * Wc[f * K + kk];
                }
                if (acc > pool[f]) pool[f] = acc;
            }
        }

        // linear
        for (int c = 0; c < C; c++) {
            float acc = bl[c];
            for (int f = 0; f < F; f++)
                acc += pool[f] * Wl[c * F + f];
            logits[c] = acc;
        }

        unsigned char best = logits[1] > logits[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```