```hypothesis
Family: label-hashngram (hashed n-gram embeddings with shallow MLP).
Why: Learns distributed representations of variable-order character n-grams (1-5) via feature hashing, capturing Kneser-Ney-like generalization and backoff neurally while scaling to large n-gram vocabularies with fixed memory. Fixed 16-byte context allows exhaustive n-gram extraction; hashing avoids dynamic tables.
Failure signal: Dev accuracy ≤ 0.50 (below Kneser-Ney's 0.5157) or inference > 50k Ir/item.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
EMBED_DIM = 32
MLP_HIDDEN = 64
ORDERS = [1, 2, 3, 4, 5]
BUCKET_SIZES = [256, 4096, 16384, 16384, 16384]
LR = 3e-3
L2 = 1e-5
BATCH = 128
EPOCHS = 10
SAMPLES = 600000

FNV_OFFSET = 0xcbf29ce484222325
FNV_PRIME = 0x100000001b3

def fnv1a_bytes(data, start, length):
    h = FNV_OFFSET
    for i in range(start, start + length):
        h ^= data[i]
        h = (h * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
    return h

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    ctx_recs = records(sys.argv[2])
    tgt_recs = records(sys.argv[3])
    X = np.array(ctx_recs)
    y = np.array([r[0] for r in tgt_recs], dtype=np.int64)
    C = card["classes"]
    n = len(X)
    assert n == len(y) and card["input"]["bytes"] == 16

    rng = np.random.default_rng(SEED)

    embeddings = []
    for bsize in BUCKET_SIZES:
        emb = rng.normal(0, 0.01, (bsize, EMBED_DIM)).astype(np.float32)
        embeddings.append(emb)

    W1 = rng.normal(0, math.sqrt(2.0 / EMBED_DIM), (EMBED_DIM, MLP_HIDDEN)).astype(np.float32)
    b1 = np.zeros(MLP_HIDDEN, np.float32)
    W2 = rng.normal(0, math.sqrt(2.0 / MLP_HIDDEN), (MLP_HIDDEN, C)).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = embeddings + [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    all_buckets = []
    for ctx in X:
        ctx_buckets = []
        for o_idx, order in enumerate(ORDERS):
            bs = BUCKET_SIZES[o_idx]
            buckets = []
            for i in range(16 - order + 1):
                if order == 1:
                    b = ctx[i]
                else:
                    h = fnv1a_bytes(ctx, i, order)
                    b = h & (bs - 1)
                buckets.append(b)
            ctx_buckets.append(np.array(buckets, dtype=np.int32))
        all_buckets.append(ctx_buckets)

    max_epochs = min(EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    for epoch in range(max_epochs):
        order_idx = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order_idx[s:s+BATCH]
            batch_ctx_buckets = [all_buckets[i] for i in idx]
            yy = y[idx]
            bs = len(yy)

            x = np.zeros((bs, EMBED_DIM), dtype=np.float32)
            for o_idx in range(len(ORDERS)):
                emb = embeddings[o_idx]
                for i in range(bs):
                    buckets = batch_ctx_buckets[i][o_idx]
                    x[i] += emb[buckets].sum(axis=0)

            h = x @ W1 + b1
            h_relu = np.maximum(h, 0)
            logits = h_relu @ W2 + b2

            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yy] -= 1.0
            probs /= bs

            grad_W2 = h_relu.T @ probs
            grad_b2 = probs.sum(axis=0)
            grad_h_relu = probs @ W2.T
            grad_h = grad_h_relu * (h > 0)
            grad_W1 = x.T @ grad_h
            grad_b1 = grad_h.sum(axis=0)
            grad_x = grad_h @ W1.T

            grad_embs = [np.zeros_like(emb) for emb in embeddings]
            for o_idx in range(len(ORDERS)):
                for i in range(bs):
                    buckets = batch_ctx_buckets[i][o_idx]
                    np.add.at(grad_embs[o_idx], buckets, grad_x[i])

            grads = grad_embs + [grad_W1, grad_b1, grad_W2, grad_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)
                if i < len(embeddings) or i == len(embeddings) or i == len(embeddings) + 2:
                    p -= LR * L2 * p

    out = bytearray()
    out += struct.pack("<I", 0x484E4746)
    out += struct.pack("<4i", EMBED_DIM, MLP_HIDDEN, C, len(ORDERS))
    for bs in BUCKET_SIZES:
        out += struct.pack("<I", bs)
    for emb in embeddings:
        out += emb.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()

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

static uint64_t fnv1a(const unsigned char *data, int len) {
    uint64_t h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    unsigned char *xb = N ? slurp(argv[2], &nx) : NULL;

    if (nw < 4) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1]<<8 | wb[2]<<16 | wb[3]<<24;
    if (magic != 0x484E4746) { fprintf(stderr, "bad magic\n"); return 3; }

    int32_t *hd = (int32_t*)(wb + 4);
    int EMBED_DIM = hd[0];
    int MLP_HIDDEN = hd[1];
    int C = hd[2];
    int NUM_ORDERS = hd[3];
    if (NUM_ORDERS != 5) { fprintf(stderr, "bad num_orders\n"); return 3; }

    uint32_t *bucket_sizes = (uint32_t*)(hd + 4);
    float *embeddings[5];
    float *ptr = (float*)(bucket_sizes + NUM_ORDERS);
    long total_emb_size = 0;
    for (int o = 0; o < NUM_ORDERS; o++) {
        embeddings[o] = ptr;
        int bs = bucket_sizes[o];
        ptr += (long)bs * EMBED_DIM;
        total_emb_size += (long)bs * EMBED_DIM;
    }
    float *W1 = ptr; ptr += (long)EMBED_DIM * MLP_HIDDEN;
    float *b1 = ptr; ptr += MLP_HIDDEN;
    float *W2 = ptr; ptr += (long)MLP_HIDDEN * C;
    float *b2 = ptr; ptr += C;

    long expected = 4 + 4*4 + 4*NUM_ORDERS + 4*(total_emb_size + (long)EMBED_DIM*MLP_HIDDEN + MLP_HIDDEN + (long)MLP_HIDDEN*C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld vs %ld\n", nw, expected); return 3; }

    float *x = (float*)malloc(EMBED_DIM * sizeof(float));
    float *h = (float*)malloc(MLP_HIDDEN * sizeof(float));
    float *logits = (float*)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *ctx = next_rec(xb, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        memset(x, 0, EMBED_DIM * sizeof(float));

        for (int j = 0; j < 16; j++) {
            int b = ctx[j];
            float *emb = embeddings[0] + b * EMBED_DIM;
            for (int d = 0; d < EMBED_DIM; d++) x[d] += emb[d];
        }

        int orders[4] = {2,3,4,5};
        for (int o_idx = 1; o_idx < 5; o_idx++) {
            int order = orders[o_idx-1];
            int bs = bucket_sizes[o_idx];
            for (int j = 0; j <= 16 - order; j++) {
                uint64_t hval = fnv1a(ctx + j, order);
                int b = hval & (bs - 1);
                float *emb = embeddings[o_idx] + (long)b * EMBED_DIM;
                for (int d = 0; d < EMBED_DIM; d++) x[d] += emb[d];
            }
        }

        for (int u = 0; u < MLP_HIDDEN; u++) {
            float sum = b1[u];
            for (int d = 0; d < EMBED_DIM; d++) sum += x[d] * W1[(long)d * MLP_HIDDEN + u];
            h[u] = sum > 0 ? sum : 0;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int u = 0; u < MLP_HIDDEN; u++) sum += h[u] * W2[(long)u * C + c];
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```