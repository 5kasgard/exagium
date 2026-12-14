```hypothesis
A single-head attention model over the 16-byte context with learned byte and positional embeddings will capture sequential dependencies better than fixed n-grams and generalize better than linear models. The attention mechanism allows dynamic weighting of context positions per example, which is crucial for language where relevant history length varies. Trained with cross-entropy and Adam, this tiny Transformer block (no feed-forward, one head) has ~22k parameters (D=64) and should exceed 0.5157 dev accuracy at inference cost near label-linear. If dev accuracy stays below 0.45, the model lacks capacity or the training dynamics are unstable.
```
```python
"""label-attn1: single-head attention over 16-byte context with learned embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format (float32, little-endian):
  magic(0x41545431), d(16), D, C(65);
  byte_emb[256*D], pos_emb[16*D], q[D], W_out[D*C], b_out[C]."""
import json, math, struct, sys

import numpy as np

D = 64
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100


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
    C = card["classes"]
    d = X.shape[1]
    assert d == 16
    rng = np.random.default_rng(SEED)

    # parameters
    byte_emb = (rng.normal(0, 0.02, (256, D))).astype(np.float32)
    pos_emb = (rng.normal(0, 0.02, (d, D))).astype(np.float32)
    q = (rng.normal(0, 0.02, D)).astype(np.float32)
    W_out = (rng.normal(0, 0.02, (D, C))).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [byte_emb, pos_emb, q, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    max_steps = min(MAX_EPOCHS * steps_per_epoch, math.ceil(SAMPLES / BATCH))

    for step in range(max_steps):
        if step % steps_per_epoch == 0:
            order = rng.permutation(n)
        idx = order[(step % steps_per_epoch) * BATCH:(step % steps_per_epoch + 1) * BATCH]
        if len(idx) == 0:
            continue
        xb = X[idx]  # (B, 16)
        yb = y[idx]  # (B,)

        # forward
        B = len(idx)
        # embeddings: (B, 16, D)
        emb = byte_emb[xb] + pos_emb[None, :, :]
        # attention scores: (B, 16)
        scores = np.einsum('bld,d->bl', emb, q) / math.sqrt(D)
        attn = softmax(scores)  # (B, 16)
        # context vector: (B, D)
        ctx = np.einsum('bl,bld->bd', attn, emb)
        # logits: (B, C)
        logits = ctx @ W_out + b_out
        probs = softmax(logits)

        # loss and gradient
        probs[np.arange(B), yb] -= 1.0
        probs /= B  # dL/dlogits

        # gradients
        grad_W_out = ctx.T @ probs + L2 * W_out
        grad_b_out = probs.sum(0)
        grad_ctx = probs @ W_out.T  # (B, D)
        grad_attn = np.einsum('bd,bld->bl', grad_ctx, emb)  # (B, 16)
        # softmax gradient
        grad_scores = attn * (grad_attn - (attn * grad_attn).sum(1, keepdims=True))  # (B, 16)
        grad_scores /= math.sqrt(D)
        grad_q = np.einsum('bl,bld->d', grad_scores, emb)
        grad_emb = np.einsum('bl,bd->bld', grad_scores, q[None, :])  # (B, 16, D)
        grad_byte_emb = np.zeros_like(byte_emb)
        np.add.at(grad_byte_emb, xb.ravel(), grad_emb.reshape(-1, D))
        grad_byte_emb += L2 * byte_emb
        grad_pos_emb = grad_emb.sum(0) + L2 * pos_emb

        grads = [grad_byte_emb, grad_pos_emb, grad_q, grad_W_out, grad_b_out]

        # Adam update
        t = step + 1
        for i, (p, gr) in enumerate(zip(params, grads)):
            m, v = state[i]
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x41545431  # "ATT1"
    out = struct.pack("<4i", magic, d, D, C)
    out += byte_emb.astype("<f4").tobytes()
    out += pos_emb.astype("<f4").tobytes()
    out += q.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-attn1 inference: single-head attention over 16-byte context.
 * ./infer weights.bin in.rec N
 * Weights layout (float32, little-endian):
 *   magic(0x41545431), d(16), D, C(65);
 *   byte_emb[256*D], pos_emb[16*D], q[D], W_out[D*C], b_out[C] */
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

static void softmax(float *x, int n) {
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
    if (nw < 16 || hd[0] != 0x41545431) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 16 || C != 65 || D <= 0) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16 + 4L * ((long)256 * D + (long)d * D + D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *byte_emb = (const float *)(hd + 4);
    const float *pos_emb = byte_emb + 256 * D;
    const float *q = pos_emb + d * D;
    const float *W_out = q + D;
    const float *b_out = W_out + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb = malloc(sizeof(float) * d * D);
    float *scores = malloc(sizeof(float) * d);
    float *ctx = malloc(sizeof(float) * D);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // embeddings: emb[j] = byte_emb[xi[j]] + pos_emb[j]
        for (int j = 0; j < d; j++) {
            const float *be = byte_emb + (long)xi[j] * D;
            const float *pe = pos_emb + (long)j * D;
            float *ej = emb + (long)j * D;
            for (int v = 0; v < D; v++) ej[v] = be[v] + pe[v];
        }

        // attention scores
        for (int j = 0; j < d; j++) {
            float sum = 0.0f;
            const float *ej = emb + (long)j * D;
            for (int v = 0; v < D; v++) sum += ej[v] * q[v];
            scores[j] = sum / sqrtf((float)D);
        }
        softmax(scores, d);

        // context vector
        for (int v = 0; v < D; v++) ctx[v] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *ej = emb + (long)j * D;
            float a = scores[j];
            for (int v = 0; v < D; v++) ctx[v] += a * ej[v];
        }

        // logits
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int v = 0; v < D; v++) sum += ctx[v] * W_out[(long)v * C + c];
            logits[c] = sum;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }

    free(emb); free(scores); free(ctx); free(logits);
    return 0;
}
```