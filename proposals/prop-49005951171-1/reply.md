```hypothesis
We propose the "label-fasthash" family: a hashed n-gram neural model. All character n-grams (orders 1–3) in the 16‑byte context are mapped to a fixed‑size embedding table via a deterministic 64‑bit hash (splitmix64). The embeddings are summed and passed through a small ReLU MLP (one hidden layer) to predict the next character. This captures n‑gram statistics like Kneser‑Ney but with a discriminative neural architecture that generalizes across similar n‑grams via shared embeddings. If dev accuracy does not exceed 0.5157, the approach fails.
```

```python
import json, math, struct, sys
import numpy as np

HASH_SIZE = 8192          # power of two
EMBED_DIM = 32
HIDDEN_SIZE = 64
C = 65
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000

def splitmix64(x):
    x = (x + 0x9e3779b97f4a7c15) & 0xFFFFFFFFFFFFFFFF
    z = x
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9 & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 27)) * 0x94d049bb133111eb & 0xFFFFFFFFFFFFFFFF
    z = z ^ (z >> 31)
    return z

def hash_tuple(tup):
    h = 0
    for v in tup:
        h = (h * 31 + v) & 0xFFFFFFFFFFFFFFFF
    return splitmix64(h) & (HASH_SIZE - 1)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def build_lookup_tables():
    unigram = np.zeros((16, 256), dtype=np.int32)
    bigram = np.zeros((15, 256, 256), dtype=np.int32)
    for pos in range(16):
        for b in range(256):
            unigram[pos, b] = hash_tuple((pos, b))
    for pos in range(15):
        for b1 in range(256):
            for b2 in range(256):
                bigram[pos, b1, b2] = hash_tuple((pos, b1, b2))
    return unigram, bigram

def get_buckets_batch(X, unigram, bigram):
    n = X.shape[0]
    buckets = np.zeros((n, 45), dtype=np.int32)
    for i in range(n):
        x = X[i]
        idx = 0
        for pos in range(16):
            buckets[i, idx] = unigram[pos, x[pos]]
            idx += 1
        for pos in range(15):
            buckets[i, idx] = bigram[pos, x[pos], x[pos+1]]
            idx += 1
        for pos in range(14):
            buckets[i, idx] = hash_tuple((pos, x[pos], x[pos+1], x[pos+2]))
            idx += 1
    return buckets

def softmax_cross_entropy_grad(logits, y):
    n = logits.shape[0]
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n

def accuracy(logits, y):
    return (logits.argmax(axis=1) == y).mean()

def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 16)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_all = X_all.shape[0]
    assert card["classes"] == C and card["input"]["bytes"] == 16

    # split: last 20% for tuning
    n_tune = n_all // 5
    X_train, y_train = X_all[:-n_tune], y_all[:-n_tune]
    X_tune, y_tune = X_all[-n_tune:], y_all[-n_tune:]
    n_train = X_train.shape[0]

    unigram, bigram = build_lookup_tables()

    rng = np.random.default_rng(SEED)
    embed = (rng.normal(0, 0.01, (HASH_SIZE, EMBED_DIM))).astype(np.float32)
    W1 = (rng.normal(0, math.sqrt(2.0 / EMBED_DIM), (EMBED_DIM, HIDDEN_SIZE))).astype(np.float32)
    b1 = np.zeros(HIDDEN_SIZE, dtype=np.float32)
    W2 = (rng.normal(0, math.sqrt(2.0 / HIDDEN_SIZE), (HIDDEN_SIZE, C))).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)

    params = [embed, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def forward(X_batch):
        buckets = get_buckets_batch(X_batch, unigram, bigram)
        summed = embed[buckets].sum(axis=1)          # (batch, EMBED_DIM)
        hidden = np.maximum(summed @ W1 + b1, 0)     # (batch, HIDDEN_SIZE)
        logits = hidden @ W2 + b2                    # (batch, C)
        return logits, summed, hidden

    best_acc = -1.0
    best_params = None
    best_epoch = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_train))
    for epoch in range(max_epochs):
        order = rng.permutation(n_train)
        for s in range(0, n_train, BATCH):
            idx = order[s:s+BATCH]
            X_batch, y_batch = X_train[idx], y_train[idx]
            logits, summed, hidden = forward(X_batch)
            grad_logits = softmax_cross_entropy_grad(logits, y_batch).astype(np.float32)

            grad_W2 = hidden.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_hidden = grad_logits @ W2.T
            grad_hidden[hidden <= 0] = 0.0
            grad_W1 = summed.T @ grad_hidden + L2 * W1
            grad_b1 = grad_hidden.sum(axis=0)
            grad_summed = grad_hidden @ W1.T

            # embedding gradients
            buckets = get_buckets_batch(X_batch, unigram, bigram)
            grad_embed = np.zeros_like(embed)
            for i in range(X_batch.shape[0]):
                for b in buckets[i]:
                    grad_embed[b] += grad_summed[i]

            grads = [grad_embed, grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # evaluate on tuning split
        logits_tune, _, _ = forward(X_tune)
        acc = accuracy(logits_tune, y_tune)
        if acc > best_acc:
            best_acc = acc
            best_epoch = epoch + 1
            best_params = [p.copy() for p in params]

    # retrain on full data for best_epoch epochs
    embed, W1, b1, W2, b2 = best_params
    params = [embed, W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for epoch in range(best_epoch):
        order = rng.permutation(n_all)
        for s in range(0, n_all, BATCH):
            idx = order[s:s+BATCH]
            X_batch, y_batch = X_all[idx], y_all[idx]
            logits, summed, hidden = forward(X_batch)
            grad_logits = softmax_cross_entropy_grad(logits, y_batch).astype(np.float32)
            grad_W2 = hidden.T @ grad_logits + L2 * W2
            grad_b2 = grad_logits.sum(axis=0)
            grad_hidden = grad_logits @ W2.T
            grad_hidden[hidden <= 0] = 0.0
            grad_W1 = summed.T @ grad_hidden + L2 * W1
            grad_b1 = grad_hidden.sum(axis=0)
            grad_summed = grad_hidden @ W1.T
            buckets = get_buckets_batch(X_batch, unigram, bigram)
            grad_embed = np.zeros_like(embed)
            for i in range(X_batch.shape[0]):
                for b in buckets[i]:
                    grad_embed[b] += grad_summed[i]
            grads = [grad_embed, grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights
    magic = 0x46484E4D  # "FHNM"
    out = struct.pack("<5i", magic, HASH_SIZE, EMBED_DIM, HIDDEN_SIZE, C)
    out += embed.astype("<f4").tobytes()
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

static inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z = z ^ (z >> 31);
    return z;
}

static inline uint32_t hash_tuple(uint64_t h, int n, ...) {
    va_list ap;
    va_start(ap, n);
    for (int i = 0; i < n; i++) {
        uint32_t v = va_arg(ap, uint32_t);
        h = h * 31 + v;
    }
    va_end(ap);
    return splitmix64(h) & 8191;  // HASH_SIZE - 1
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 20 || hd[0] != 0x46484E4D) { fprintf(stderr, "bad weights\n"); return 3; }
    int HASH_SIZE = hd[1], EMBED_DIM = hd[2], HIDDEN_SIZE = hd[3], C = hd[4];
    if (C < 1 || C > 256 || HASH_SIZE != 8192) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *embed = (const float *)(hd + 5);
    const float *W1 = embed + (long)HASH_SIZE * EMBED_DIM;
    const float *b1 = W1 + (long)EMBED_DIM * HIDDEN_SIZE;
    const float *W2 = b1 + HIDDEN_SIZE;
    const float *b2 = W2 + (long)HIDDEN_SIZE * C;
    long expected = 20 + 4L * ((long)HASH_SIZE * EMBED_DIM + (long)EMBED_DIM * HIDDEN_SIZE + HIDDEN_SIZE + (long)HIDDEN_SIZE * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *summed = malloc(sizeof(float) * EMBED_DIM);
    float *hidden = malloc(sizeof(float) * HIDDEN_SIZE);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        memset(summed, 0, sizeof(float) * EMBED_DIM);

        for (int pos_u = 0; pos_u < 16; pos_u++) {
            uint32_t bucket = hash_tuple(0, 2, pos_u, xi[pos_u]);
            const float *e = embed + (long)bucket * EMBED_DIM;
            for (int d = 0; d < EMBED_DIM; d++) summed[d] += e[d];
        }
        for (int pos_b = 0; pos_b < 15; pos_b++) {
            uint32_t bucket = hash_tuple(0, 3, pos_b, xi[pos_b], xi[pos_b+1]);
            const float *e = embed + (long)bucket * EMBED_DIM;
            for (int d = 0; d < EMBED_DIM; d++) summed[d] += e[d];
        }
        for (int pos_t = 0; pos_t < 14; pos_t++) {
            uint32_t bucket = hash_tuple(0, 4, pos_t, xi[pos_t], xi[pos_t+1], xi[pos_t+2]);
            const float *e = embed + (long)bucket * EMBED_DIM;
            for (int d = 0; d < EMBED_DIM; d++) summed[d] += e[d];
        }

        for (int h = 0; h < HIDDEN_SIZE; h++) {
            float acc = b1[h];
            for (int d = 0; d < EMBED_DIM; d++) acc += summed[d] * W1[(long)d * HIDDEN_SIZE + h];
            hidden[h] = acc > 0.0f ? acc : 0.0f;
        }

        for (int c = 0; c < C; c++) {
            float acc = b2[c];
            for (int h = 0; h < HIDDEN_SIZE; h++) acc += hidden[h] * W2[(long)h * C + c];
            logits[c] = acc;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```