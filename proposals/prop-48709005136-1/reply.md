```hypothesis
Family: char-embed-mlp (character embedding + position-specific MLP).
Why: Kneser-Ney n-grams model sequences but lack semantic similarity between characters. This model learns 32-dim embeddings for all 256 byte values, applies position-specific linear projections (16×32→128) with ReLU, sums across positions, then predicts with a 128→65 output layer. It captures both sequential position and character similarity with ~84K params (vs 524K for label-mlp16's first layer), trained end-to-end with cross-entropy. Expect >0.52 dev accuracy at ~15K Ir/item.
Failure signal: dev accuracy ≤0.5157 (label-kn) or Ir/item >50K.
```

```python
"""char-embed-mlp: character embedding + position-specific MLP for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, numpy only.
Architecture: embed[256,32] -> 16×(32->128 ReLU) -> sum -> 128->65 linear.
Adam lr=3e-3, L2=1e-4, batch=64, epochs=30."""
import json, math, struct, sys

import numpy as np

D, H, C = 32, 128, 65
SEED, LR, L2, BATCH, EPOCHS = 1, 3e-3, 1e-4, 64, 30
MAGIC = 0x4E455431  # "NET1"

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
    assert d == 16
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # He init for embeddings and linear layers
    E = (rng.normal(0, math.sqrt(2.0 / 256), (256, D))).astype(np.float32)
    W = (rng.normal(0, math.sqrt(2.0 / D), (d, D, H))).astype(np.float32)
    b = np.zeros((d, H), dtype=np.float32)
    V = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    c = np.zeros(C, dtype=np.float32)

    params = [E, W, b, V, c]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(Xb):
        # Xb: (B, d) uint8
        B = Xb.shape[0]
        h_sum = np.zeros((B, H), dtype=np.float32)
        for j in range(d):
            emb = E[Xb[:, j]]           # (B, D)
            pre = emb @ W[j] + b[j]     # (B, H)
            np.maximum(pre, 0, out=pre) # ReLU in-place
            h_sum += pre
        logits = h_sum @ V + c          # (B, C)
        return logits, h_sum

    def backward(Xb, yb, h_sum, logits):
        B = Xb.shape[0]
        # dL/dlogits
        probs = np.exp(logits - logits.max(axis=1, keepdims=True))
        probs /= probs.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        probs /= B
        # dL/dV, dL/dc
        gV = h_sum.T @ probs + L2 * V
        gc = probs.sum(axis=0)
        # dL/dh_sum
        gh = probs @ V.T                # (B, H)
        # backprop through sum and ReLU
        gW = np.zeros_like(W)
        gb = np.zeros_like(b)
        gE = np.zeros_like(E)
        for j in range(d):
            emb = E[Xb[:, j]]           # (B, D)
            pre = emb @ W[j] + b[j]     # (B, H)
            relu_mask = (pre > 0).astype(np.float32)
            gh_j = gh * relu_mask       # (B, H)
            gW[j] = emb.T @ gh_j + L2 * W[j]
            gb[j] = gh_j.sum(axis=0)
            # dL/demb
            gemb = gh_j @ W[j].T        # (B, D)
            # scatter-add to gE
            np.add.at(gE, Xb[:, j], gemb)
        return [gE, gW, gb, gV, gc]

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            logits, h_sum = forward(Xb)
            grads = backward(Xb, yb, h_sum, logits)
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, D, H, C; then E, W, b, V, c (all float32 LE)
    out = struct.pack("<5i", MAGIC, d, D, H, C)
    out += E.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += c.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* char-embed-mlp inference: ./infer weights.bin in.rec N
 * Input: 16-byte records. Output: 1-byte class index per record. */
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
    if (nw < 20 || hd[0] != 0x4E455431) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], D = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || D != 32 || H != 128 || C != 65) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20
        + 4L * 256 * D
        + 4L * d * D * H
        + 4L * d * H
        + 4L * H * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *E = p; p += 256 * D;
    const float *W = p; p += d * D * H;
    const float *b = p; p += d * H;
    const float *V = p; p += H * C;
    const float *c = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *h_sum = (float *)calloc(H, sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));
    float *emb = (float *)malloc(D * sizeof(float));
    float *pre = (float *)malloc(H * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(h_sum, 0, H * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *e = E + xi[j] * D;
            memcpy(emb, e, D * sizeof(float));
            const float *Wj = W + j * D * H;
            const float *bj = b + j * H;
            for (int h = 0; h < H; h++) {
                float sum = bj[h];
                for (int u = 0; u < D; u++) sum += emb[u] * Wj[u * H + h];
                pre[h] = sum > 0.0f ? sum : 0.0f;
                h_sum[h] += pre[h];
            }
        }
        for (int cidx = 0; cidx < C; cidx++) {
            float sum = c[cidx];
            for (int h = 0; h < H; h++) sum += h_sum[h] * V[h * C + cidx];
            logits[cidx] = sum;
        }
        unsigned char best = 0;
        for (int cidx = 1; cidx < C; cidx++)
            if (logits[cidx] > logits[best]) best = (unsigned char)cidx;
        put_rec(stdout, &best, 1);
    }
    free(h_sum); free(logits); free(emb); free(pre);
    return 0;
}
```