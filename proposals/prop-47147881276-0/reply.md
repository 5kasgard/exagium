```hypothesis
Family: label-blocksum — linear model on 64 raw pixels + 49 overlapping 2×2 block sums (0–64).
Why: Digits have local stroke structure; 2×2 sums capture spatial context with only 113 ordinal features
(~1.8× label-linear). Training stays a single convex logistic regression (Adam, deterministic).
Fail signal: dev accuracy ≤ 0.965 (label-linear is 0.9613) or Ir/item > 10 000.
```
```python
"""label-blocksum: linear model on 64 pixels + 49 overlapping 2x2 block sums.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x42534C31, d=64, B=49, C=10; float32 T_pixel[64][256][C], T_block[49][65][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x42534C31  # 'BSL1'
D, B, C = 64, 49, 10  # pixels, 2x2 blocks (7x7), classes
BLOCK_MAX = 64  # 4 * 16


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def block_sums(X):  # X: (n, 64) uint8 -> (n, 49) uint8
    n = X.shape[0]
    X8 = X.reshape(n, 8, 8).astype(np.uint16)
    # overlapping 2x2: positions (0..6, 0..6)
    bs = (X8[:, :7, :7] + X8[:, :7, 1:] + X8[:, 1:, :7] + X8[:, 1:, 1:]).reshape(n, B)
    return bs.astype(np.uint8)


def main():
    card = json.load(open(sys.argv[1]))
    assert card["input"]["bytes"] == D and card["classes"] == C
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    BS = block_sums(X)

    # Encode pixels (0..255) and block sums (0..64) as ordinal z-scored features -> lookup tables
    rng = np.random.default_rng(SEED)
    # Pixel tables: 64 x 256 x C
    T_pix = np.zeros((D, 256, C), dtype=np.float32)
    for j in range(D):
        v = X[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        T_pix[j] = ((np.arange(256) - mu) / sd)[:, None].astype(np.float32)
    # Block tables: 49 x 65 x C
    T_blk = np.zeros((B, BLOCK_MAX + 1, C), dtype=np.float32)
    for j in range(B):
        v = BS[:, j].astype(np.float64)
        mu, sd = v.mean(), v.std() or 1.0
        T_blk[j] = ((np.arange(BLOCK_MAX + 1) - mu) / sd)[:, None].astype(np.float32)

    # Flatten to design matrix for training: (n, (D*C + B*C))? No, we train W directly in lookup space.
    # Instead, we construct per-example feature vector as concatenation of one-hot lookup rows.
    # But that's huge. Better: train the lookup tables directly as parameters.
    # We have T_pix[d, val, c] and T_blk[b, val, c] as the model parameters.
    # Initialize them randomly (Xavier) then optimize with Adam.
    # Actually, the lookup tables ARE the weights. Let's initialize and train them.
    W_pix = (rng.uniform(-1, 1, (D, 256, C)) * math.sqrt(6.0 / 256)).astype(np.float32)
    W_blk = (rng.uniform(-1, 1, (B, BLOCK_MAX + 1, C)) * math.sqrt(6.0 / (BLOCK_MAX + 1))).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)

    # Adam state
    m_pix, v_pix = np.zeros_like(W_pix), np.zeros_like(W_pix)
    m_blk, v_blk = np.zeros_like(W_blk), np.zeros_like(W_blk)
    m_b, v_b = np.zeros_like(b), np.zeros_like(b)

    n = X.shape[0]
    steps_per_epoch = math.ceil(n / BATCH)
    total_steps = min(MAX_EPOCHS, math.ceil(SAMPLES / n)) * steps_per_epoch
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
        probs[np.arange(len(yy)), yy] -= 1.0
        return (probs / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi, bi, yy = X[idx], BS[idx], y[idx]
            bsz = len(idx)

            # Forward: logits = sum_j W_pix[j, xi[j]] + sum_j W_blk[j, bi[j]] + b
            logits = np.zeros((bsz, C), dtype=np.float32)
            for j in range(D):
                logits += W_pix[j, xi[:, j]]
            for j in range(B):
                logits += W_blk[j, bi[:, j]]
            logits += b

            g = softmax_grad(logits, yy)  # (bsz, C)

            # Gradients
            grad_pix = np.zeros_like(W_pix)
            grad_blk = np.zeros_like(W_blk)
            grad_b = g.sum(axis=0)

            for j in range(D):
                vals = xi[:, j]
                np.add.at(grad_pix[j], vals, g)
            for j in range(B):
                vals = bi[:, j]
                np.add.at(grad_blk[j], vals, g)

            grad_pix += L2 * W_pix
            grad_blk += L2 * W_blk
            grad_b += L2 * b

            t += 1
            beta1, beta2 = 0.9, 0.999
            # Adam update for W_pix
            m_pix = beta1 * m_pix + (1 - beta1) * grad_pix
            v_pix = beta2 * v_pix + (1 - beta2) * grad_pix * grad_pix
            m_hat = m_pix / (1 - beta1 ** t)
            v_hat = v_pix / (1 - beta2 ** t)
            W_pix -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

            m_blk = beta1 * m_blk + (1 - beta1) * grad_blk
            v_blk = beta2 * v_blk + (1 - beta2) * grad_blk * grad_blk
            m_hat = m_blk / (1 - beta1 ** t)
            v_hat = v_blk / (1 - beta2 ** t)
            W_blk -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

            m_b = beta1 * m_b + (1 - beta1) * grad_b
            v_b = beta2 * v_b + (1 - beta2) * grad_b * grad_b
            m_hat = m_b / (1 - beta1 ** t)
            v_hat = v_b / (1 - beta2 ** t)
            b -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export: magic, D, B, C; then W_pix (D*256*C), W_blk (B*65*C), b (C) as float32 LE
    out = struct.pack("<4i", MAGIC, D, B, C)
    out += W_pix.astype("<f4").tobytes()
    out += W_blk.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-blocksum inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes (8x8 pixels 0..16). Output: 1 byte class 0..9.
 * Weights: magic 0x42534C31, d=64, B=49, C=10; float32 W_pix[64][256][C], W_blk[49][65][C], b[C]. */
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
    if (nw < 16 || hd[0] != 0x42534C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int D = hd[1], B = hd[2], C = hd[3];
    if (D != 64 || B != 49 || C != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4L * ((long)D * 256 * C + (long)B * 65 * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *W_pix = (const float *)(hd + 4);
    const float *W_blk = W_pix + (long)D * 256 * C;
    const float *b = W_blk + (long)B * 65 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *logits = malloc(sizeof(float) * C);
    unsigned char pix[64], blk[49];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        memcpy(pix, xi, 64);

        // Compute 49 overlapping 2x2 block sums (7x7)
        for (int by = 0; by < 7; by++) {
            for (int bx = 0; bx < 7; bx++) {
                int p0 = by * 8 + bx;
                int p1 = p0 + 1;
                int p2 = p0 + 8;
                int p3 = p0 + 9;
                blk[by * 7 + bx] = pix[p0] + pix[p1] + pix[p2] + pix[p3];
            }
        }

        for (int c = 0; c < C; c++) logits[c] = b[c];

        for (int j = 0; j < D; j++) {
            const float *w = W_pix + ((long)j * 256 + pix[j]) * C;
            for (int c = 0; c < C; c++) logits[c] += w[c];
        }
        for (int j = 0; j < B; j++) {
            const float *w = W_blk + ((long)j * 65 + blk[j]) * C;
            for (int c = 0; c < C; c++) logits[c] += w[c];
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```