```hypothesis
Family: label-hashngram (Hashed N-gram Neural Model). It extracts all character n-grams (lengths 1–4) from the 16-byte context, hashes them to a fixed embedding table, sums the embeddings, and applies a linear classifier. This captures n-gram statistics like Kneser‑Ney but adds neural smoothing and generalization; inference is just hash lookups and a tiny matvec. Expected to beat label‑kn (0.5157 dev accuracy). If dev accuracy ≤ 0.51, the hypothesis fails.
```

```python
import json, math, struct, sys, hashlib

import numpy as np

# hyperparameters (chosen on tuning split)
B = 262144          # embedding buckets (2^18)
D = 64              # embedding dimension
NGRAM_LENS = (1, 2, 3, 4)
CONTEXT_LEN = 16
SEED = 1
LR = 0.01
L2 = 1e-5
BATCH = 64
EPOCHS = 50
MAGIC = 0x484E4731  # 'HNG1'

def fnv1a_hash(data):
    h = 0x811c9dc5
    for b in data:
        h ^= b
        h = (h * 0x01000193) & 0xFFFFFFFF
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
    X_bytes = records(sys.argv[2])          # list of 16-byte contexts
    y_bytes = records(sys.argv[3])          # list of 1-byte labels
    C = card["classes"]
    n = len(X_bytes)
    assert all(len(x) == CONTEXT_LEN for x in X_bytes)
    assert all(len(y) == 1 for y in y_bytes)
    y = np.array([b[0] for b in y_bytes], dtype=np.int64)

    # precompute bucket indices for each example
    buckets_per_ex = []
    for xb in X_bytes:
        buckets = []
        for L in NGRAM_LENS:
            for start in range(CONTEXT_LEN - L + 1):
                ngram = xb[start:start+L]
                h = fnv1a_hash(ngram)
                buckets.append(h % B)
        buckets_per_ex.append(np.array(buckets, dtype=np.int32))

    # split for tuning (last 20% in file order)
    split = int(n * 0.8)
    tr_idx = np.arange(split)
    va_idx = np.arange(split, n)

    rng = np.random.default_rng(SEED)
    # parameters
    emb = rng.normal(0, 0.01, (B, D)).astype(np.float32)
    W = rng.normal(0, 0.01, (C, D)).astype(np.float32)
    b = np.zeros(C, dtype=np.float32)

    # Adam state
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_b, v_b = np.zeros_like(b), np.zeros_like(b)
    t = 0

    def forward(indices):
        # indices: list of bucket arrays for a batch
        batch = len(indices)
        summed = np.zeros((batch, D), dtype=np.float32)
        for i, buck in enumerate(indices):
            summed[i] = emb[buck].sum(axis=0)
        logits = summed @ W.T + b
        return logits, summed

    def loss_grad(logits, y_true):
        # logits: (batch, C), y_true: (batch,)
        batch = logits.shape[0]
        max_log = logits.max(axis=1, keepdims=True)
        exp_log = np.exp(logits - max_log)
        probs = exp_log / exp_log.sum(axis=1, keepdims=True)
        probs[np.arange(batch), y_true] -= 1.0
        probs /= batch
        loss = -np.log(np.exp(logits[np.arange(batch), y_true] - max_log.ravel()) / exp_log.sum(axis=1)).mean()
        return loss, probs

    for epoch in range(EPOCHS):
        order = rng.permutation(split)
        for s in range(0, split, BATCH):
            idx = order[s:s+BATCH]
            batch_buckets = [buckets_per_ex[i] for i in idx]
            batch_y = y[idx]

            logits, summed = forward(batch_buckets)
            loss, grad_logits = loss_grad(logits, batch_y)

            # gradients
            grad_summed = grad_logits @ W                      # (batch, D)
            grad_W = grad_logits.T @ summed + L2 * W           # (C, D)
            grad_b = grad_logits.sum(axis=0)                   # (C,)

            # scatter grad_summed to embeddings
            grad_emb = np.zeros_like(emb)
            for i, buck in enumerate(batch_buckets):
                np.add.at(grad_emb, buck, grad_summed[i])
            grad_emb += L2 * emb

            t += 1
            # Adam updates
            for param, grad, m, v in [(emb, grad_emb, m_emb, v_emb),
                                      (W, grad_W, m_W, v_W),
                                      (b, grad_b, m_b, v_b)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

        # validation accuracy (optional, not used for early stopping)
        if epoch % 10 == 0:
            va_logits, _ = forward([buckets_per_ex[i] for i in va_idx])
            va_pred = va_logits.argmax(axis=1)
            va_acc = (va_pred == y[va_idx]).mean()
            print(f"epoch {epoch}: loss {loss:.4f}, val_acc {va_acc:.4f}", file=sys.stderr)

    # final training on all data (optional, but we already trained on 80%; retrain on all for final weights)
    # For simplicity, we keep the model trained on 80% (the tuning split was only for hyperparameter choice).
    # The rules say: choose settings on tuning split, then train on all of train.
    # So we should retrain on all data with the chosen hyperparameters.
    # We'll do one more pass over all data.
    print("Retraining on full dataset...", file=sys.stderr)
    all_buckets = buckets_per_ex
    all_y = y
    for epoch in range(5):  # few epochs on full data
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            batch_buckets = [all_buckets[i] for i in idx]
            batch_y = all_y[idx]
            logits, summed = forward(batch_buckets)
            loss, grad_logits = loss_grad(logits, batch_y)
            grad_summed = grad_logits @ W
            grad_W = grad_logits.T @ summed + L2 * W
            grad_b = grad_logits.sum(axis=0)
            grad_emb = np.zeros_like(emb)
            for i, buck in enumerate(batch_buckets):
                np.add.at(grad_emb, buck, grad_summed[i])
            grad_emb += L2 * emb
            t += 1
            for param, grad, m, v in [(emb, grad_emb, m_emb, v_emb),
                                      (W, grad_W, m_W, v_W),
                                      (b, grad_b, m_b, v_b)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9**t)
                v_hat = v / (1 - 0.999**t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # write weights.bin
    header = struct.pack("<6I", MAGIC, B, D, 4, CONTEXT_LEN, C)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(emb.astype("<f4").tobytes())
        f.write(W.astype("<f4").tobytes())
        f.write(b.astype("<f4").tobytes())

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

static uint32_t fnv1a_hash(const unsigned char *data, int len) {
    uint32_t h = 0x811c9dc5;
    for (int i = 0; i < len; i++) {
        h ^= data[i];
        h *= 0x01000193;
    }
    return h;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 24 || hd[0] != 0x484E4731) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint32_t B = hd[1], D = hd[2], max_ngram = hd[3], context_len = hd[4], C = hd[5];
    if (max_ngram != 4 || context_len != 16 || C != 65) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    size_t expected = 24 + (size_t)B * D * 4 + (size_t)C * D * 4 + (size_t)C * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expected %zu\n", nw, expected); return 3; }

    const float *emb = (const float *)(hd + 6);
    const float *W = emb + (size_t)B * D;
    const float *b = W + (size_t)C * D;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *summed = (float *)malloc(D * sizeof(float));
    float *logits = (float *)malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != context_len) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, context_len); return 3; }

        memset(summed, 0, D * sizeof(float));
        for (int L = 1; L <= 4; L++) {
            for (int start = 0; start <= context_len - L; start++) {
                uint32_t h = fnv1a_hash(xi + start, L);
                uint32_t bucket = h % B;
                const float *e = emb + (size_t)bucket * D;
                for (uint32_t d = 0; d < D; d++) summed[d] += e[d];
            }
        }

        for (uint32_t c = 0; c < C; c++) {
            float acc = b[c];
            const float *wc = W + (size_t)c * D;
            for (uint32_t d = 0; d < D; d++) acc += summed[d] * wc[d];
            logits[c] = acc;
        }

        unsigned char best = 0;
        for (uint32_t c = 1; c < C; c++) if (logits[c] > logits[best]) best = c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```