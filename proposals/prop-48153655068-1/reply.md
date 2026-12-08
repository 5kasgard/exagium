```hypothesis
Hashed n-gram embedding model (FastText-style) with one hidden ReLU layer. It extracts all 1..4-grams from the 16-byte context, hashes them into a fixed bucket table, sums their embeddings, then passes through a small MLP. This captures the same n-gram statistics as Kneser-Ney but with distributed representations that generalize better across similar contexts. Expect dev accuracy > 0.5157 (label-kn). If it fails to beat Kneser-Ney, it will match it at lower CPU cost because inference is just 58 hash lookups, two matvecs, and a ReLU.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-3, 1e-5, 256, 12
MAX_N = 4
NUM_BUCKETS = 200000
EMBED_DIM = 64
HIDDEN_DIM = 128

def fnv1a_32(buf: bytes) -> int:
    h = 0x811c9dc5
    for b in buf:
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

def ngram_buckets(seq, max_n, num_buckets):
    """Return list of bucket indices for all n-grams (1..max_n) in seq."""
    buckets = []
    L = len(seq)
    for n in range(1, max_n + 1):
        for i in range(L - n + 1):
            h = fnv1a_32(seq[i:i+n])
            buckets.append(h % num_buckets)
    return buckets

def main():
    card = json.load(open(sys.argv[1]))
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    C = card["classes"]
    d = card["input"]["bytes"]
    assert d == 16

    n = len(X_recs)
    # Build bucket indices for each training example
    bucket_lists = [ngram_buckets(rec, MAX_N, NUM_BUCKETS) for rec in X_recs]
    y = np.array([r[0] for r in y_recs], dtype=np.int64)

    rng = np.random.default_rng(SEED)
    # Embeddings
    E = (rng.normal(0, 0.01, (NUM_BUCKETS, EMBED_DIM))).astype(np.float32)
    # Hidden layer
    W1 = (rng.normal(0, math.sqrt(2.0 / EMBED_DIM), (EMBED_DIM, HIDDEN_DIM))).astype(np.float32)
    b1 = np.zeros(HIDDEN_DIM, np.float32)
    # Output layer
    W2 = (rng.normal(0, math.sqrt(2.0 / HIDDEN_DIM), (HIDDEN_DIM, C))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [E, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            bs = len(idx)
            # Forward
            emb_sum = np.zeros((bs, EMBED_DIM), np.float32)
            for i, ex_idx in enumerate(idx):
                for bkt in bucket_lists[ex_idx]:
                    emb_sum[i] += E[bkt]
            hidden = emb_sum @ W1 + b1
            hidden_relu = np.maximum(hidden, 0)
            logits = hidden_relu @ W2 + b2
            # Softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), y[idx]] -= 1.0
            probs /= bs
            # Backward
            grad_W2 = hidden_relu.T @ probs
            grad_b2 = probs.sum(axis=0)
            grad_hidden = probs @ W2.T
            grad_hidden[hidden <= 0] = 0.0
            grad_W1 = emb_sum.T @ grad_hidden
            grad_b1 = grad_hidden.sum(axis=0)
            grad_emb_sum = grad_hidden @ W1.T
            grad_E = np.zeros_like(E)
            for i, ex_idx in enumerate(idx):
                for bkt in bucket_lists[ex_idx]:
                    grad_E[bkt] += grad_emb_sum[i]
            grads = [grad_E, grad_W1, grad_b1, grad_W2, grad_b2]
            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                if i == 0:
                    gr += L2 * p
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    magic = 0x484E4731  # 'HNG1'
    hdr = struct.pack("<7i", magic, d, MAX_N, NUM_BUCKETS, EMBED_DIM, HIDDEN_DIM, C)
    out = hdr
    out += E.astype("<f4").tobytes()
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

static uint32_t fnv1a_32(const unsigned char *buf, int len) {
    uint32_t h = 0x811c9dc5u;
    for (int i = 0; i < len; i++) {
        h ^= buf[i];
        h *= 0x01000193u;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 28 || hd[0] != 0x484E4731) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], max_n = hd[2], num_buckets = hd[3], embed_dim = hd[4], hidden_dim = hd[5], C = hd[6];
    if (d != 16 || max_n != 4 || C != 65 || embed_dim != 64 || hidden_dim != 128 || num_buckets != 200000) {
        fprintf(stderr, "unexpected architecture params\n"); return 3;
    }
    size_t expected = 28
        + (size_t)num_buckets * embed_dim * 4
        + (size_t)embed_dim * hidden_dim * 4
        + (size_t)hidden_dim * 4
        + (size_t)hidden_dim * C * 4
        + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *E = (const float *)(hd + 7);
    const float *W1 = E + (size_t)num_buckets * embed_dim;
    const float *b1 = W1 + (size_t)embed_dim * hidden_dim;
    const float *W2 = b1 + hidden_dim;
    const float *b2 = W2 + (size_t)hidden_dim * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = calloc(embed_dim, sizeof(float));
    float *hidden = malloc(hidden_dim * sizeof(float));
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memset(emb_sum, 0, embed_dim * sizeof(float));
        for (int n = 1; n <= max_n; n++) {
            for (int start = 0; start <= d - n; start++) {
                uint32_t bucket = fnv1a_32(xi + start, n) % (uint32_t)num_buckets;
                const float *e = E + (size_t)bucket * embed_dim;
                for (int j = 0; j < embed_dim; j++) emb_sum[j] += e[j];
            }
        }
        for (int h = 0; h < hidden_dim; h++) {
            float sum = b1[h];
            for (int j = 0; j < embed_dim; j++) sum += emb_sum[j] * W1[(size_t)j * hidden_dim + h];
            hidden[h] = sum > 0.0f ? sum : 0.0f;
        }
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            for (int h = 0; h < hidden_dim; h++) sum += hidden[h] * W2[(size_t)h * C + c];
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```