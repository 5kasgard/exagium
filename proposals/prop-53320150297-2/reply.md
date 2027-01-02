```hypothesis
Family: label-attn1 (single-head attention over 16-byte context with learned embeddings).
Why: Character-level language modeling benefits from modeling pairwise interactions between context positions. Attention captures variable-length dependencies more flexibly than fixed n-grams, while the tiny model (E=32, H=64) stays fast. The 16-byte fixed context makes the 16x16 attention matrix trivial to compute.
Failure signal: Dev accuracy ≤ 0.5157 (label‑kn) or inference cost ≥ label‑gbdt.
```

```python
"""label-attn1: single-head attention over 16-byte context with per-position embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Architecture: embed[16][256][E] -> Q,K,V projections (shared E x E) -> attention (16x16) ->
take last position -> ReLU FFN (E->H->C) -> softmax. Adam lr=3e-3, L2=1e-4, batch=64.
Exported as float32 little-endian: magic=0x4154544E, d=16, E, H, C; then embed[d*256*E],
W_Q[E*E], W_K[E*E], W_V[E*E], W1[E*H], b1[H], W2[H*C], b2[C]."""
import json, math, struct, sys

import numpy as np

E, H = 32, 64
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax(x):
    x = x - x.max(axis=-1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    assert d == 16
    rng = np.random.default_rng(SEED)

    # init parameters
    embed = (rng.normal(0, 0.02, (d, 256, E))).astype(np.float32)
    W_Q = (rng.normal(0, 0.02, (E, E))).astype(np.float32)
    W_K = (rng.normal(0, 0.02, (E, E))).astype(np.float32)
    W_V = (rng.normal(0, 0.02, (E, E))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0 / E), (E, H))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (H, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [embed, W_Q, W_K, W_V, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    max_steps = min(MAX_EPOCHS * steps_per_epoch, math.ceil(SAMPLES / BATCH))
    t = 0

    for _ in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            if t >= max_steps:
                break
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, 16)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # forward
            # embed: (B, 16, E)
            emb = embed[np.arange(d)[:, None], xb.T].transpose(1, 0, 2)  # (B, 16, E)
            Q = emb @ W_Q                      # (B, 16, E)
            K = emb @ W_K
            V = emb @ W_V
            # attention scores: (B, 16, 16)
            scores = (Q @ K.transpose(0, 2, 1)) * (1.0 / math.sqrt(E))
            attn = softmax(scores)
            ctx = attn @ V                     # (B, 16, E)
            last = ctx[:, -1, :]               # (B, E)
            h = np.maximum(last @ W1 + b1, 0)  # (B, H)
            logits = h @ W2 + b2               # (B, C)

            # loss gradient
            probs = softmax(logits)
            probs[np.arange(B), yb] -= 1.0
            probs /= B

            # backward
            grad_W2 = h.T @ probs + L2 * W2
            grad_b2 = probs.sum(0)
            grad_h = probs @ W2.T
            grad_h[h <= 0] = 0.0
            grad_W1 = last.T @ grad_h + L2 * W1
            grad_b1 = grad_h.sum(0)
            grad_last = grad_h @ W2.T          # (B, E)

            # backprop through attention (last position only)
            # ctx = attn @ V, we need grad for V, attn, then Q,K
            grad_ctx = np.zeros_like(ctx)      # (B, 16, E)
            grad_ctx[:, -1, :] = grad_last
            grad_V = attn.transpose(0, 2, 1) @ grad_ctx   # (B, 16, E)
            grad_attn = grad_ctx @ V.transpose(0, 2, 1)   # (B, 16, 16)
            # softmax backward
            grad_scores = attn * (grad_attn - (attn * grad_attn).sum(axis=-1, keepdims=True))
            grad_scores *= (1.0 / math.sqrt(E))
            grad_Q = grad_scores @ K
            grad_K = grad_scores.transpose(0, 2, 1) @ Q
            # Q = emb @ W_Q, etc.
            grad_W_Q = emb.transpose(0, 2, 1) @ grad_Q
            grad_W_Q = grad_W_Q.sum(0) + L2 * W_Q
            grad_W_K = emb.transpose(0, 2, 1) @ grad_K
            grad_W_K = grad_W_K.sum(0) + L2 * W_K
            grad_W_V = emb.transpose(0, 2, 1) @ grad_V
            grad_W_V = grad_W_V.sum(0) + L2 * W_V
            grad_emb = grad_Q @ W_Q.T + grad_K @ W_K.T + grad_V @ W_V.T  # (B, 16, E)

            # embed gradient: scatter-add
            grad_embed = np.zeros_like(embed)
            for j in range(d):
                np.add.at(grad_embed[j], xb[:, j], grad_emb[:, j, :])

            grads = [grad_embed, grad_W_Q, grad_W_K, grad_W_V, grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    out = struct.pack("<5i", 0x4154544E, d, E, H, C)
    out += embed.astype("<f4").tobytes()
    out += W_Q.astype("<f4").tobytes()
    out += W_K.astype("<f4").tobytes()
    out += W_V.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-attn1 inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format (little-endian): magic(0x4154544E), d, E, H, C (int32 each),
 * then embed[d*256*E], W_Q[E*E], W_K[E*E], W_V[E*E], W1[E*H], b1[H], W2[H*C], b2[C] (all float32). */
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

static void matvec(const float *A, const float *x, float *y, int rows, int cols) {
    for (int i = 0; i < rows; i++) {
        float sum = 0.0f;
        for (int j = 0; j < cols; j++) sum += A[i * cols + j] * x[j];
        y[i] = sum;
    }
}

static void matmul(const float *A, const float *B, float *C, int M, int N, int K) {
    // C = A * B, A: MxK, B: KxN, C: MxN
    for (int i = 0; i < M; i++)
        for (int j = 0; j < N; j++) {
            float sum = 0.0f;
            for (int k = 0; k < K; k++) sum += A[i * K + k] * B[k * N + j];
            C[i * N + j] = sum;
        }
}

static void softmax_inplace(float *x, int n) {
    float maxv = x[0];
    for (int i = 1; i < n; i++) if (x[i] > maxv) maxv = x[i];
    float sum = 0.0f;
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - maxv); sum += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= sum;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x4154544E) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], E = hd[2], H = hd[3], C = hd[4];
    if (d != 16 || C != 65 || E <= 0 || H <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 20L + 4L * ((long)d * 256 * E + 3L * E * E + (long)E * H + H + (long)H * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 5);
    const float *embed = p; p += (long)d * 256 * E;
    const float *W_Q = p; p += (long)E * E;
    const float *W_K = p; p += (long)E * E;
    const float *W_V = p; p += (long)E * E;
    const float *W1 = p; p += (long)E * H;
    const float *b1 = p; p += H;
    const float *W2 = p; p += (long)H * C;
    const float *b2 = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    // buffers
    float emb[16 * 32];      // max E=32, d=16
    float Q[16 * 32], K[16 * 32], V[16 * 32];
    float scores[16 * 16];
    float attn[16 * 16];
    float ctx[16 * 32];
    float last[32];
    float h[64];             // max H=64
    float logits[65];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embed lookup
        for (int j = 0; j < d; j++) {
            const float *e = embed + ((long)j * 256 + xi[j]) * E;
            memcpy(emb + j * E, e, E * sizeof(float));
        }

        // Q, K, V = emb * W
        matmul(emb, W_Q, Q, d, E, E);   // emb: d x E, W_Q: E x E -> Q: d x E
        matmul(emb, W_K, K, d, E, E);
        matmul(emb, W_V, V, d, E, E);

        // scores = Q * K^T / sqrt(E)
        float scale = 1.0f / sqrtf((float)E);
        for (int r = 0; r < d; r++) {
            for (int c = 0; c < d; c++) {
                float sum = 0.0f;
                for (int k2 = 0; k2 < E; k2++) sum += Q[r * E + k2] * K[c * E + k2];
                scores[r * d + c] = sum * scale;
            }
        }

        // softmax per row
        for (int r = 0; r < d; r++) softmax_inplace(scores + r * d, d);
        memcpy(attn, scores, d * d * sizeof(float));

        // ctx = attn * V
        matmul(attn, V, ctx, d, E, d);  // attn: d x d, V: d x E -> ctx: d x E

        // take last row
        memcpy(last, ctx + (d - 1) * E, E * sizeof(float));

        // FFN: h = relu(last * W1 + b1)
        for (int j = 0; j < H; j++) {
            float sum = b1[j];
            for (int k2 = 0; k2 < E; k2++) sum += last[k2] * W1[k2 * H + j];
            h[j] = sum > 0.0f ? sum : 0.0f;
        }

        // logits = h * W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int j = 0; j < H; j++) sum += h[j] * W2[j * C + c];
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