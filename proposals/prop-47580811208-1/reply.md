```hypothesis
The label-attn family uses a single-head attention mechanism over the 16 context positions with learned key/value embeddings per position and byte. This allows the model to dynamically weight relevant context positions for each prediction, capturing dependencies that fixed n-grams or position-independent embeddings miss. On tinyshakespeare, where different characters depend on different context lengths, attention should outperform Kneser-Ney. If dev accuracy is not above 0.5157, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

D = 48                # embedding dimension
SEED = 1
LR = 3e-3
L2 = 1e-5
BATCH = 128
SAMPLES = 600000
MAX_EPOCHS = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 16
    C = card["classes"]                 # 65

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # key_emb[d, 256, D], val_emb[d, 256, D], query[D], W_out[D, C], b_out[C]
    scale = math.sqrt(6.0 / (256 + D))
    key_emb = rng.uniform(-scale, scale, (d, 256, D)).astype(np.float32)
    val_emb = rng.uniform(-scale, scale, (d, 256, D)).astype(np.float32)
    query = rng.uniform(-scale, scale, D).astype(np.float32)
    W_out = rng.uniform(-scale, scale, (D, C)).astype(np.float32)
    b_out = np.zeros(C, np.float32)

    params = [key_emb, val_emb, query, W_out, b_out]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]                 # (B, d)
            yb = y[idx]                 # (B,)
            B = xb.shape[0]

            # gather embeddings
            k = key_emb[np.arange(d)[:, None], xb.T]  # (d, B, D)
            v = val_emb[np.arange(d)[:, None], xb.T]  # (d, B, D)

            # attention scores: (d, B)
            scores = np.einsum('dbd,d->db', k, query)
            scores -= scores.max(axis=0, keepdims=True)
            attn = np.exp(scores)
            attn /= attn.sum(axis=0, keepdims=True)   # (d, B)

            # context vector: (B, D)
            ctx = np.einsum('db,dbd->bd', attn, v)

            # logits: (B, C)
            logits = ctx @ W_out + b_out
            logits -= logits.max(axis=1, keepdims=True)
            probs = np.exp(logits)
            probs /= probs.sum(axis=1, keepdims=True)

            # gradient
            grad_logits = probs
            grad_logits[np.arange(B), yb] -= 1.0
            grad_logits /= B

            # output layer gradients
            grad_W_out = ctx.T @ grad_logits + L2 * W_out
            grad_b_out = grad_logits.sum(axis=0)

            # context gradient
            grad_ctx = grad_logits @ W_out.T          # (B, D)

            # attention gradient
            grad_attn = np.einsum('bd,dbd->db', grad_ctx, v)   # (d, B)
            grad_v = attn[:, :, None] * grad_ctx[None, :, :]   # (d, B, D)

            # scores gradient (softmax)
            grad_scores = attn * (grad_attn - (attn * grad_attn).sum(axis=0, keepdims=True))

            # key embeddings gradient
            grad_k = grad_scores[:, :, None] * query[None, None, :]   # (d, B, D)

            # query gradient
            grad_query = np.einsum('db,dbd->d', grad_scores, k)

            # scatter back to parameter arrays
            grad_key_emb = np.zeros_like(key_emb)
            grad_val_emb = np.zeros_like(val_emb)
            for j in range(d):
                np.add.at(grad_key_emb[j], xb[:, j], grad_k[j])
                np.add.at(grad_val_emb[j], xb[:, j], grad_v[j])

            grads = [grad_key_emb, grad_val_emb, grad_query, grad_W_out, grad_b_out]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights: magic, d, D, C, then arrays in order
    magic = 0x4154544E  # "ATTN"
    out = struct.pack("<4i", magic, d, D, C)
    for arr in params:
        out += arr.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 16 || hd[0] != 0x4154544E) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], D = hd[2], C = hd[3];
    if (d != 16 || C != 65 || D <= 0 || D > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * D * 2 + D + (long)D * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *key_emb = p; p += (long)d * 256 * D;
    const float *val_emb = p; p += (long)d * 256 * D;
    const float *query = p; p += D;
    const float *W_out = p; p += (long)D * C;
    const float *b_out = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *scores = malloc(sizeof(float) * d);
    float *attn = malloc(sizeof(float) * d);
    float *ctx = malloc(sizeof(float) * D);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // compute attention scores
        for (int j = 0; j < d; j++) {
            const float *kj = key_emb + ((long)j * 256 + xi[j]) * D;
            float sum = 0.0f;
            for (int m = 0; m < D; m++) sum += kj[m] * query[m];
            scores[j] = sum;
        }
        // softmax
        float max_s = scores[0];
        for (int j = 1; j < d; j++) if (scores[j] > max_s) max_s = scores[j];
        float sum_exp = 0.0f;
        for (int j = 0; j < d; j++) {
            attn[j] = expf(scores[j] - max_s);
            sum_exp += attn[j];
        }
        for (int j = 0; j < d; j++) attn[j] /= sum_exp;

        // context vector
        for (int m = 0; m < D; m++) ctx[m] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *vj = val_emb + ((long)j * 256 + xi[j]) * D;
            float w = attn[j];
            for (int m = 0; m < D; m++) ctx[m] += w * vj[m];
        }

        // output logits
        for (int c = 0; c < C; c++) {
            float sum = b_out[c];
            for (int m = 0; m < D; m++) sum += ctx[m] * W_out[(long)m * C + c];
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