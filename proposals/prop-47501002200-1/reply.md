```hypothesis
Family: label-attn1 (single-head attention over 16-byte context with shared embeddings).
Why: Character-level language modeling benefits from modeling interactions between positions; attention captures variable-length dependencies better than fixed n-grams or linear models while remaining extremely lightweight (~13k parameters). The 16-byte context is short enough for exact attention to be fast.
Failure indication: If dev accuracy is not above 0.52 (beating label-kn's 0.5157) or inference cost exceeds label-linear by more than 2x, the approach does not deliver.
```

```python
"""label-attn1: single-head attention over 16-byte context with shared embeddings.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only. Exports weights as:
int32 magic 0x4154544E, D, context_len=16, num_classes=65;
float32 emb[256*D], pos_emb[16*D], query[D], W_out[D*65], b_out[65]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then trained on all)
D = 64
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 30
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N, ctx = X.shape
    C = card["classes"]
    assert ctx == 16 and C == 65

    rng = np.random.default_rng(SEED)

    # Parameters
    emb = (rng.normal(0, 0.01, (256, D))).astype(np.float32)
    pos_emb = (rng.normal(0, 0.01, (ctx, D))).astype(np.float32)
    query = (rng.normal(0, 0.01, (D,))).astype(np.float32)
    W_out = (rng.normal(0, 0.01, (D, C))).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [emb, pos_emb, query, W_out, b_out]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    indices = np.arange(N)
    for epoch in range(EPOCHS):
        rng.shuffle(indices)
        for s in range(0, N, BATCH):
            idx = indices[s:s + BATCH]
            xb = X[idx]          # (B,16)
            yb = y[idx]          # (B,)
            B = len(yb)

            # Forward
            e = emb[xb] + pos_emb                 # (B,16,D)
            scores = e @ query                    # (B,16)
            scores_max = scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores - scores_max)
            attn = exp_scores / exp_scores.sum(axis=1, keepdims=True)  # (B,16)
            context = (attn[:, :, None] * e).sum(axis=1)               # (B,D)
            logits = context @ W_out + b_out       # (B,65)
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            # Loss (cross-entropy)
            loss = -np.log(probs[np.arange(B), yb] + 1e-12).mean()

            # Backward
            dlogits = probs
            dlogits[np.arange(B), yb] -= 1.0
            dlogits /= B

            dW_out = context.T @ dlogits + L2 * W_out
            db_out = dlogits.sum(axis=0)

            dcontext = dlogits @ W_out.T                     # (B,D)

            # Gradient from context = attn @ e
            d_attn = (dcontext[:, None, :] * e).sum(axis=2)  # (B,16)
            de_from_context = dcontext[:, None, :] * attn[:, :, None]  # (B,16,D)

            # Gradient through softmax
            dscores = attn * (d_attn - (attn * d_attn).sum(axis=1, keepdims=True))  # (B,16)

            # Gradient from scores = e @ query
            de_from_scores = dscores[:, :, None] * query       # (B,16,D)
            dquery = (dscores[:, :, None] * e).sum(axis=(0,1)) # (D,)

            de = de_from_context + de_from_scores              # (B,16,D)

            # Gradient for pos_emb (shared across batch)
            dpos_emb = de.sum(axis=0) + L2 * pos_emb

            # Gradient for emb (scatter add)
            demb = np.zeros_like(emb)
            np.add.at(demb, xb.reshape(-1), de.reshape(-1, D))
            demb += L2 * emb

            grads = [demb, dpos_emb, dquery, dW_out, db_out]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = BETA1 * m[i] + (1 - BETA1) * gr
                v[i] = BETA2 * v[i] + (1 - BETA2) * (gr * gr)
                m_hat = m[i] / (1 - BETA1 ** t)
                v_hat = v[i] / (1 - BETA2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Pack weights
    magic = 0x4154544E  # 'ATTN' little-endian
    out = struct.pack("<4i", magic, D, ctx, C)
    out += emb.astype("<f4").tobytes()
    out += pos_emb.astype("<f4").tobytes()
    out += query.astype("<f4").tobytes()
    out += W_out.astype("<f4").tobytes()
    out += b_out.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-attn1 inference: ./infer weights.bin in.rec N
 * Input record: 16 bytes. Output record: 1 byte (class index).
 * Weights format: int32 magic(0x4154544E), D, ctx(16), C(65);
 * float32 emb[256*D], pos_emb[16*D], query[D], W_out[D*C], b_out[C]. */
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
    if (nw < 16 || hd[0] != 0x4154544E) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int D = hd[1], ctx = hd[2], C = hd[3];
    if (ctx != 16 || C != 65 || D <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)256 * D + (long)ctx * D + D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 4);
    const float *pos_emb = emb + 256 * D;
    const float *query = pos_emb + ctx * D;
    const float *W_out = query + D;
    const float *b_out = W_out + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *e = malloc(sizeof(float) * ctx * D);
    float *scores = malloc(sizeof(float) * ctx);
    float *attn = malloc(sizeof(float) * ctx);
    float *context = malloc(sizeof(float) * D);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != ctx) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, ctx); return 3; }

        // e = emb[xi] + pos_emb
        for (int j = 0; j < ctx; j++) {
            const float *emb_row = emb + (long)xi[j] * D;
            const float *pos_row = pos_emb + (long)j * D;
            float *out_row = e + (long)j * D;
            for (int d = 0; d < D; d++) out_row[d] = emb_row[d] + pos_row[d];
        }

        // scores = e @ query
        for (int j = 0; j < ctx; j++) {
            float sum = 0.0f;
            const float *row = e + (long)j * D;
            for (int d = 0; d < D; d++) sum += row[d] * query[d];
            scores[j] = sum;
        }

        // softmax
        float max_s = scores[0];
        for (int j = 1; j < ctx; j++) if (scores[j] > max_s) max_s = scores[j];
        float sum_exp = 0.0f;
        for (int j = 0; j < ctx; j++) {
            attn[j] = expf(scores[j] - max_s);
            sum_exp += attn[j];
        }
        for (int j = 0; j < ctx; j++) attn[j] /= sum_exp;

        // context = sum_j attn[j] * e[j]
        for (int d = 0; d < D; d++) context[d] = 0.0f;
        for (int j = 0; j < ctx; j++) {
            const float *row = e + (long)j * D;
            float a = attn[j];
            for (int d = 0; d < D; d++) context[d] += a * row[d];
        }

        // logits = context @ W_out + b_out
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int d = 0; d < D; d++) sum += context[d] * W_out[(long)d * C + c];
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