```hypothesis
Family: label-hashngram (hashed n-gram neural interpolator).
Why: Kneser-Ney (label-kn) uses fixed interpolation of low-order n-grams. This model learns a context-dependent interpolation of empirical n-gram distributions (orders 1–6) via a tiny MLP, using feature hashing to fit high-order statistics in a fixed 8192-bucket table. The neural combiner can weigh longer matches more heavily when they are reliable and back off smoothly otherwise, surpassing fixed-formula smoothing.
Failure signal: dev accuracy ≤ 0.5157 (label-kn) or inference > 2× label-linear cost.
```

```python
"""Hashed n-gram neural interpolator for next-byte prediction.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Builds a fixed-size hash table of empirical next-char distributions for n-gram orders 1..6,
then trains a 1-hidden-layer MLP (64 ReLU) to combine them into a final prediction.
Weight format: magic 0x484E474C, int32[d,ORDER,BUCKETS,C,H], float32 logprob[BUCKETS,C], W1[6*C,H], b1[H], W2[H,C], b2[C]."""
import json, math, struct, sys

import numpy as np

MAX_ORDER = 6
BUCKETS = 8192
HIDDEN = 64
SMOOTH = 0.1
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x484E474C  # 'LGNH'

def fnv1a_32(data: bytes) -> int:
    h = 0x811c9dc5
    for b in data:
        h ^= b
        h = (h * 0x01000193) & 0xffffffff
    return h

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    ctx_recs = records(sys.argv[2])
    tgt_recs = records(sys.argv[3])
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(ctx_recs)
    assert all(len(c) == d for c in ctx_recs) and all(len(t) == 1 for t in tgt_recs)

    # 1) Accumulate counts in hash buckets per order
    counts = np.zeros((MAX_ORDER, BUCKETS, C), dtype=np.uint32)
    for ctx, tgt in zip(ctx_recs, tgt_recs):
        c = tgt[0]
        for o in range(1, MAX_ORDER + 1):
            ngram = ctx[-o:]
            bucket = fnv1a_32(ngram) % BUCKETS
            counts[o - 1, bucket, c] += 1

    # 2) Convert to log-probabilities with smoothing
    tot = counts.sum(axis=2, keepdims=True)
    logprob = np.log((counts + SMOOTH) / (tot + SMOOTH * C)).astype(np.float32)  # [ORDER, BUCKETS, C]

    # 3) Build training features: for each example, concat logprob vectors for orders 1..6
    feat = np.zeros((n, MAX_ORDER * C), dtype=np.float32)
    y = np.zeros(n, dtype=np.int64)
    for i, (ctx, tgt) in enumerate(zip(ctx_recs, tgt_recs)):
        y[i] = tgt[0]
        off = 0
        for o in range(1, MAX_ORDER + 1):
            ngram = ctx[-o:]
            bucket = fnv1a_32(ngram) % BUCKETS
            feat[i, off:off + C] = logprob[o - 1, bucket]
            off += C

    # 4) Train small MLP: input 6*C -> HIDDEN (ReLU) -> C
    k = MAX_ORDER * C
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, HIDDEN)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(HIDDEN, np.float32)
    W2 = (rng.uniform(-1, 1, (HIDDEN, C)) * math.sqrt(6.0 / HIDDEN)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(logits, targets):
        logits = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(logits, dtype=np.float32)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(len(targets)), targets] -= 1.0
        return (probs / len(targets)).astype(np.float32)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = feat[idx], y[idx]
            # forward
            h = xb @ W1 + b1
            h = np.maximum(h, 0, dtype=np.float32)
            logits = h @ W2 + b2
            g = softmax_grad(logits, yb)
            # backward
            gW2 = h.T @ g + L2 * W2
            gb2 = g.sum(0)
            gh = g @ W2.T
            gh[h <= 0] = 0.0
            gW1 = xb.T @ gh + L2 * W1
            gb1 = gh.sum(0)
            grads = [gW1, gb1, gW2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # 5) Write weights
    hdr = struct.pack("<5i", MAGIC, d, MAX_ORDER, BUCKETS, C, HIDDEN)
    body = logprob.tobytes() + W1.tobytes() + b1.tobytes() + W2.tobytes() + b2.tobytes()
    open(sys.argv[4], "wb").write(hdr + body)

if __name__ == "__main__":
    main()
```

```c
/* Hashed n-gram neural interpolator: ./infer weights.bin in.rec N
 * Input record: 16 bytes context. Output record: 1 byte class index.
 * Weight format: magic 0x484E474C, int32[d,ORDER,BUCKETS,C,H], float32 logprob[ORDER][BUCKETS][C],
 *                W1[6*C][H], b1[H], W2[H][C], b2[C]. */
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

static uint32_t fnv1a_32(const unsigned char *data, int len) {
    uint32_t h = 0x811c9dc5u;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= 0x01000193u;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x484E474C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], ORDER = hd[2], BUCKETS = hd[3], C = hd[4], H = hd[5];
    if (!(d == 16 && ORDER == 6 && BUCKETS == 8192 && C == 65 && H == 64)) {
        fprintf(stderr, "unexpected header values\n"); return 3;
    }
    size_t expected = 24
        + (size_t)ORDER * BUCKETS * C * sizeof(float)
        + (size_t)ORDER * C * H * sizeof(float)
        + (size_t)H * sizeof(float)
        + (size_t)H * C * sizeof(float)
        + (size_t)C * sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *logprob = (const float *)(hd + 6);
    const float *W1 = logprob + (size_t)ORDER * BUCKETS * C;
    const float *b1 = W1 + (size_t)ORDER * C * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (size_t)H * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *hidden = malloc(sizeof(float) * H);
    float *logits = malloc(sizeof(float) * C);
    const int IN_DIM = ORDER * C;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Build input: concat logprob vectors for orders 1..6
        float *inp = hidden; // reuse hidden buffer for input (size H=64 >= 390? no, 64<390)
        // need separate input buffer
        static float input_buf[6 * 65]; // ORDER*C = 390, small, stack is fine
        for (int o = 1; o <= ORDER; o++) {
            uint32_t bucket = fnv1a_32(xi + d - o, o) % BUCKETS;
            const float *src = logprob + ((size_t)(o - 1) * BUCKETS + bucket) * C;
            memcpy(input_buf + (o - 1) * C, src, C * sizeof(float));
        }

        // hidden = ReLU(input @ W1 + b1)
        for (int h = 0; h < H; h++) {
            float sum = b1[h];
            for (int j = 0; j < IN_DIM; j++) sum += input_buf[j] * W1[(size_t)j * H + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }

        // logits = hidden @ W2 + b2
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < H; h++) sum += hidden[h] * W2[(size_t)h * C + c];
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