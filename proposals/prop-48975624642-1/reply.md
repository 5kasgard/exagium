```hypothesis
Family: label-ngramhash (hashed n-gram embeddings with linear output).
Why: Character-level language modeling benefits from variable-length context (n-grams).
Kneser-Ney uses count-based smoothing; this learns distributed embeddings for hashed n-grams (orders 1-5),
generalizing across similar contexts and capturing nonlinear combinations via the embedding sum.
Inference is fast: 5 hash lookups, 32-d vector sum, 32x65 matrix multiply.
Failure: If dev accuracy < 0.5157 (Kneser-Ney) or inference cost exceeds label-kn significantly.
```
```python
import json, struct, sys
import numpy as np

SEED = 42
MAX_ORDER = 5
HASH_BITS = 20
TABLE_SIZE = 1 << HASH_BITS
EMBED_DIM = 32
LR = 0.01
BATCH_SIZE = 256
EPOCHS = 30
L2 = 1e-5
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8
MAGIC = 0x4E47484A

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_hashes(contexts, max_order, table_size):
    n = contexts.shape[0]
    hashes = np.zeros((n, max_order), dtype=np.uint32)
    mask = table_size - 1
    for i in range(n):
        ctx = contexts[i]
        for o in range(max_order):
            start = 16 - (o + 1)
            ngram = ctx[start:16]
            h = 2166136261
            for b in ngram:
                h ^= b
                h = (h * 16777619) & 0xFFFFFFFF
            hashes[i, o] = h & mask
    return hashes

def main():
    card = json.load(open(sys.argv[1]))
    X_recs = records(sys.argv[2])
    y_recs = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_recs), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in y_recs], dtype=np.int64)
    n, d = X.shape
    assert d == 16
    C = card["classes"]
    assert C == 65

    print("Computing hashes...", file=sys.stderr)
    hashes = compute_hashes(X, MAX_ORDER, TABLE_SIZE)

    rng = np.random.default_rng(SEED)
    embeddings = rng.normal(0, 0.01, (TABLE_SIZE, EMBED_DIM)).astype(np.float32)
    output_matrix = rng.normal(0, 0.01, (EMBED_DIM, C)).astype(np.float32)

    m_emb = np.zeros_like(embeddings)
    v_emb = np.zeros_like(embeddings)
    m_out = np.zeros_like(output_matrix)
    v_out = np.zeros_like(output_matrix)

    t = 0
    indices = np.arange(n)

    for epoch in range(EPOCHS):
        rng.shuffle(indices)
        total_loss = 0.0
        correct = 0
        for batch_start in range(0, n, BATCH_SIZE):
            idx = indices[batch_start:batch_start + BATCH_SIZE]
            B = len(idx)
            batch_hashes = hashes[idx]
            batch_y = y[idx]

            flat_hashes = batch_hashes.ravel()
            unique_hashes, inverse = np.unique(flat_hashes, return_inverse=True)
            inverse = inverse.reshape(B, MAX_ORDER)
            U = len(unique_hashes)

            emb_u = embeddings[unique_hashes]

            context_vecs = np.zeros((B, EMBED_DIM), dtype=np.float32)
            for o in range(MAX_ORDER):
                context_vecs += emb_u[inverse[:, o]]

            logits = context_vecs @ output_matrix
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)

            log_probs = np.log(probs[np.arange(B), batch_y] + 1e-12)
            loss = -log_probs.mean()
            total_loss += loss * B
            pred = probs.argmax(axis=1)
            correct += (pred == batch_y).sum()

            dlogits = probs
            dlogits[np.arange(B), batch_y] -= 1.0
            dlogits /= B

            grad_out = context_vecs.T @ dlogits
            grad_out += L2 * output_matrix

            grad_ctx = dlogits @ output_matrix.T

            grad_emb_u = np.zeros((U, EMBED_DIM), dtype=np.float32)
            for o in range(MAX_ORDER):
                np.add.at(grad_emb_u, inverse[:, o], grad_ctx)
            grad_emb_u += L2 * emb_u

            t += 1
            m_out = BETA1 * m_out + (1 - BETA1) * grad_out
            v_out = BETA2 * v_out + (1 - BETA2) * (grad_out * grad_out)
            m_hat = m_out / (1 - BETA1 ** t)
            v_hat = v_out / (1 - BETA2 ** t)
            output_matrix -= LR * m_hat / (np.sqrt(v_hat) + EPS)

            m_emb_u = m_emb[unique_hashes]
            v_emb_u = v_emb[unique_hashes]
            m_emb_u = BETA1 * m_emb_u + (1 - BETA1) * grad_emb_u
            v_emb_u = BETA2 * v_emb_u + (1 - BETA2) * (grad_emb_u * grad_emb_u)
            m_hat_u = m_emb_u / (1 - BETA1 ** t)
            v_hat_u = v_emb_u / (1 - BETA2 ** t)
            embeddings[unique_hashes] -= LR * m_hat_u / (np.sqrt(v_hat_u) + EPS)
            m_emb[unique_hashes] = m_emb_u
            v_emb[unique_hashes] = v_emb_u

        acc = correct / n
        avg_loss = total_loss / n
        print(f"Epoch {epoch+1}/{EPOCHS}: loss={avg_loss:.4f}, acc={acc:.4f}", file=sys.stderr)

    out_bytes = struct.pack("<5i", MAGIC, TABLE_SIZE, EMBED_DIM, MAX_ORDER, C)
    out_bytes += embeddings.astype("<f4").tobytes()
    out_bytes += output_matrix.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out_bytes)
    print(f"Saved weights to {sys.argv[4]}", file=sys.stderr)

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

static uint32_t fnv1a(const unsigned char *data, int len) {
    uint32_t hash = 2166136261u;
    for (int i = 0; i < len; i++) {
        hash ^= data[i];
        hash *= 16777619u;
    }
    return hash;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x4E47484A) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t table_size = hd[1];
    int32_t embed_dim = hd[2];
    int32_t max_order = hd[3];
    int32_t num_classes = hd[4];
    if (table_size <= 0 || embed_dim <= 0 || max_order <= 0 || num_classes <= 0 || num_classes > 256) {
        fprintf(stderr, "bad weights params\n"); return 3;
    }
    long expected = 20L + 4L * ((long)table_size * embed_dim + (long)embed_dim * num_classes);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *embeddings = (const float *)(hd + 5);
    const float *output_matrix = embeddings + (long)table_size * embed_dim;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *context_vec = (float *)malloc(sizeof(float) * embed_dim);
    float *logits = (float *)malloc(sizeof(float) * num_classes);
    if (!context_vec || !logits) { fprintf(stderr, "malloc failed\n"); return 3; }

    uint32_t mask = (uint32_t)table_size - 1;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 16) { fprintf(stderr, "item %ld is %u bytes, not 16\n", i, k); return 3; }

        memset(context_vec, 0, sizeof(float) * embed_dim);

        for (int o = 1; o <= max_order; o++) {
            int start = 16 - o;
            uint32_t h = fnv1a(xi + start, o);
            uint32_t idx = h & mask;
            const float *emb = embeddings + (long)idx * embed_dim;
            for (int d = 0; d < embed_dim; d++) {
                context_vec[d] += emb[d];
            }
        }

        for (int c = 0; c < num_classes; c++) {
            float sum = 0.0f;
            for (int d = 0; d < embed_dim; d++) {
                sum += context_vec[d] * output_matrix[(long)d * num_classes + c];
            }
            logits[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < num_classes; c++) {
            if (logits[c] > logits[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }

    return 0;
}
```